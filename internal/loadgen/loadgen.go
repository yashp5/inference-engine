// Package loadgen generates closed-loop load against /v1/completions: the
// workload helpers behind bench/ and the server's /v1/loadtest API.
package loadgen

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/yashp5/inference-engine/internal/types"
)

// MixEntry is one tokens:weight pair of a mix such as "16:0.8,256:0.2".
type MixEntry struct {
	Tokens int
	Weight float64
}

func ParseMix(s string) ([]MixEntry, error) {
	var mix []MixEntry
	for field := range strings.SplitSeq(s, ",") {
		tok, w, ok := strings.Cut(strings.TrimSpace(field), ":")
		if !ok {
			return nil, fmt.Errorf("%q: want tokens:weight", field)
		}
		t, err := strconv.Atoi(tok)
		if err != nil || t <= 0 {
			return nil, fmt.Errorf("%q: bad token count", field)
		}
		wf, err := strconv.ParseFloat(w, 64)
		if err != nil || wf <= 0 {
			return nil, fmt.Errorf("%q: bad weight", field)
		}
		mix = append(mix, MixEntry{t, wf})
	}
	if len(mix) == 0 {
		return nil, fmt.Errorf("empty mix")
	}
	return mix, nil
}

// BuildWorkload draws n token counts from mix; same seed, same sequence.
func BuildWorkload(mix []MixEntry, n int, seed uint64) []int {
	var total float64
	for _, m := range mix {
		total += m.Weight
	}
	r := rand.New(rand.NewPCG(seed, 0))
	out := make([]int, n)
	for i := range out {
		x := r.Float64() * total
		out[i] = mix[len(mix)-1].Tokens
		for _, m := range mix {
			if x < m.Weight {
				out[i] = m.Tokens
				break
			}
			x -= m.Weight
		}
	}
	return out
}

// promptWords are one TinyLlama token each, so MakePrompt(n) is n prompt
// tokens counting BOS ("Once upon a time" is 4 + BOS). Other tokenizers land
// close, not exact; the trace's Admitted.prompt_tokens has the real count.
var promptWords = strings.Fields("the cat sat on the mat and the dog ran to the park")

func MakePrompt(tokens int) string {
	var b strings.Builder
	b.WriteString("Once upon a time")
	for i := range max(tokens-5, 0) {
		b.WriteByte(' ')
		b.WriteString(promptWords[i%len(promptWords)])
	}
	return b.String()
}

// Spec is one load test, as the /v1/loadtest API takes it.
type Spec struct {
	Model        string `json:"model,omitempty"`
	Concurrency  int    `json:"concurrency"`
	Requests     int    `json:"requests"`
	MaxTokens    string `json:"max_tokens"`    // mix, e.g. "16:0.8,256:0.2"
	PromptTokens string `json:"prompt_tokens"` // mix; empty = 5 tokens
	Seed         uint64 `json:"seed,omitempty"`
}

// Limits keep a load test from being a way to flood the server.
type Limits struct {
	MaxConcurrency int
	MaxRequests    int
}

type plan struct {
	maxTokens []int
	prompts   []string
}

func (s Spec) plan(l Limits) (plan, error) {
	if s.Concurrency < 1 || s.Concurrency > l.MaxConcurrency {
		return plan{}, fmt.Errorf("concurrency must be 1–%d", l.MaxConcurrency)
	}
	if s.Requests < 1 || s.Requests > l.MaxRequests {
		return plan{}, fmt.Errorf("requests must be 1–%d", l.MaxRequests)
	}
	maxMix, err := ParseMix(s.MaxTokens)
	if err != nil {
		return plan{}, fmt.Errorf("max_tokens: %w", err)
	}
	p := plan{maxTokens: BuildWorkload(maxMix, s.Requests, s.Seed), prompts: make([]string, s.Requests)}
	lens := slices.Repeat([]int{5}, s.Requests)
	if s.PromptTokens != "" {
		promptMix, err := ParseMix(s.PromptTokens)
		if err != nil {
			return plan{}, fmt.Errorf("prompt_tokens: %w", err)
		}
		// its own stream: adding a prompt mix keeps the max_tokens sequence
		lens = BuildWorkload(promptMix, s.Requests, s.Seed+1)
	}
	for i, n := range lens {
		p.prompts[i] = MakePrompt(n)
	}
	return p, nil
}

// Status is a run's progress; the API returns it as is.
type Status struct {
	State    string    `json:"state"` // idle, running, done, stopped
	Spec     *Spec     `json:"spec,omitempty"`
	Started  time.Time `json:"started,omitzero"`
	WallMs   int64     `json:"wall_ms"`
	Sent     int       `json:"sent"`
	OK       int       `json:"ok"`
	Rejected int       `json:"rejected"` // 429: rate limited or queue full
	TimedOut int       `json:"timed_out"`
	Failed   int       `json:"failed"` // other statuses and transport errors
	P50Ms    int64     `json:"p50_ms"`
	P95Ms    int64     `json:"p95_ms"`
	LastErr  string    `json:"last_error,omitempty"`
}

var ErrBusy = errors.New("a load test is already running")

// Runner runs one load test at a time against url (/v1/completions).
type Runner struct {
	url    string
	client *http.Client
	limits Limits

	mu        sync.Mutex
	status    Status
	latencies []time.Duration
	cancel    context.CancelFunc
	done      chan struct{}
}

func NewRunner(url string, limits Limits, requestTimeout time.Duration) *Runner {
	return &Runner{
		url:    url,
		client: &http.Client{Timeout: requestTimeout},
		limits: limits,
		status: Status{State: "idle"},
	}
}

func (r *Runner) Status() Status {
	r.mu.Lock()
	defer r.mu.Unlock()
	s := r.status
	if s.State == "running" {
		s.WallMs = time.Since(s.Started).Milliseconds()
	}
	s.P50Ms, s.P95Ms = percentile(r.latencies, 50), percentile(r.latencies, 95)
	return s
}

// Start validates spec and starts the run in the background.
func (r *Runner) Start(spec Spec) (Status, error) {
	p, err := spec.plan(r.limits)
	if err != nil {
		return Status{}, err
	}
	r.mu.Lock()
	if r.status.State == "running" {
		r.mu.Unlock()
		return Status{}, ErrBusy
	}
	ctx, cancel := context.WithCancel(context.Background())
	r.cancel, r.done = cancel, make(chan struct{})
	r.status = Status{State: "running", Spec: &spec, Started: time.Now()}
	r.latencies = r.latencies[:0]
	r.mu.Unlock()

	go r.run(ctx, spec, p)
	return r.Status(), nil
}

// Stop cancels a running test and waits for its requests to end.
func (r *Runner) Stop() {
	r.mu.Lock()
	cancel, done := r.cancel, r.done
	r.mu.Unlock()
	if cancel == nil {
		return
	}
	cancel()
	<-done
}

func (r *Runner) run(ctx context.Context, spec Spec, p plan) {
	defer close(r.done)
	jobs := make(chan int)
	var wg sync.WaitGroup
	for range spec.Concurrency {
		wg.Go(func() {
			for i := range jobs {
				r.one(ctx, spec.Model, p.prompts[i], p.maxTokens[i])
			}
		})
	}
feed:
	for i := range spec.Requests {
		select {
		case jobs <- i:
		case <-ctx.Done():
			break feed
		}
	}
	close(jobs)
	wg.Wait()

	r.mu.Lock()
	defer r.mu.Unlock()
	r.status.WallMs = time.Since(r.status.Started).Milliseconds()
	r.status.State = "done"
	if ctx.Err() != nil {
		r.status.State = "stopped"
	}
	r.cancel()
	r.cancel = nil
}

func (r *Runner) one(ctx context.Context, model, prompt string, maxTokens int) {
	body, _ := json.Marshal(&types.CompletionsRequest{Model: model, Prompt: prompt, MaxTokens: maxTokens, Temperature: 0.7})
	r.mu.Lock()
	r.status.Sent++
	r.mu.Unlock()

	sent := time.Now()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, r.url, bytes.NewReader(body))
	if err != nil {
		r.record(0, 0, err)
		return
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := r.client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			err = nil // stopped: not a failure of the server
		}
		r.record(0, 0, err)
		return
	}
	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	r.record(resp.StatusCode, time.Since(sent), nil)
}

func (r *Runner) record(code int, latency time.Duration, err error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	s := &r.status
	switch {
	case err != nil:
		s.Failed++
		s.LastErr = err.Error()
	case code == 0:
		// cancelled by Stop
	case code == http.StatusOK:
		s.OK++
		r.latencies = append(r.latencies, latency)
	case code == http.StatusTooManyRequests:
		s.Rejected++
	case code == http.StatusGatewayTimeout || code == http.StatusRequestTimeout:
		s.TimedOut++
	default:
		s.Failed++
		s.LastErr = fmt.Sprintf("HTTP %d", code)
	}
}

func percentile(d []time.Duration, p int) int64 {
	if len(d) == 0 {
		return 0
	}
	sorted := slices.Clone(d)
	slices.Sort(sorted)
	return sorted[(len(sorted)-1)*p/100].Milliseconds()
}
