package loadgen

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/yashp5/inference-engine/internal/types"
)

var limits = Limits{MaxConcurrency: 8, MaxRequests: 100}

func waitDone(t *testing.T, r *Runner) Status {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if s := r.Status(); s.State != "running" {
			return s
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("load test never finished")
	return Status{}
}

func TestRunCountsOutcomes(t *testing.T) {
	var mu sync.Mutex
	var maxTokens []int
	var promptWords []int
	var n atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req types.CompletionsRequest
		json.NewDecoder(r.Body).Decode(&req)
		mu.Lock()
		maxTokens = append(maxTokens, req.MaxTokens)
		promptWords = append(promptWords, len(strings.Fields(req.Prompt)))
		mu.Unlock()
		if n.Add(1)%4 == 0 {
			w.WriteHeader(http.StatusTooManyRequests)
			return
		}
		w.Write([]byte(`{}`))
	}))
	defer srv.Close()

	r := NewRunner(srv.URL, limits, time.Second)
	if _, err := r.Start(Spec{Concurrency: 3, Requests: 20, MaxTokens: "16:1", PromptTokens: "64:1"}); err != nil {
		t.Fatal(err)
	}
	s := waitDone(t, r)
	if s.State != "done" || s.Sent != 20 || s.OK != 15 || s.Rejected != 5 || s.Failed != 0 {
		t.Fatalf("status %+v", s)
	}
	for i := range maxTokens {
		// 64 tokens = BOS + 63 words ("Once upon a time" is 4 of them)
		if maxTokens[i] != 16 || promptWords[i] != 63 {
			t.Fatalf("request %d: max_tokens %d, %d prompt words", i, maxTokens[i], promptWords[i])
		}
	}
}

func TestStartValidatesAndAllowsOneRun(t *testing.T) {
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-release:
		case <-r.Context().Done():
		}
	}))
	defer srv.Close()
	defer close(release)
	r := NewRunner(srv.URL, limits, 5*time.Second)

	for _, bad := range []Spec{
		{Concurrency: 9, Requests: 1, MaxTokens: "16:1"},
		{Concurrency: 1, Requests: 101, MaxTokens: "16:1"},
		{Concurrency: 1, Requests: 1, MaxTokens: "16"},
		{Concurrency: 1, Requests: 1, MaxTokens: "16:1", PromptTokens: "x:1"},
	} {
		if _, err := r.Start(bad); err == nil {
			t.Errorf("accepted %+v", bad)
		}
	}

	spec := Spec{Concurrency: 2, Requests: 50, MaxTokens: "16:1"}
	if _, err := r.Start(spec); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Start(spec); !errors.Is(err, ErrBusy) {
		t.Fatalf("second start: %v", err)
	}
	r.Stop() // the fake server holds every request; Stop must still return
	s := r.Status()
	if s.State != "stopped" || s.Failed != 0 || s.Sent > 2 {
		t.Fatalf("after stop: %+v", s)
	}
	if _, err := r.Start(spec); err != nil {
		t.Fatalf("start after stop: %v", err)
	}
	r.Stop()
}
