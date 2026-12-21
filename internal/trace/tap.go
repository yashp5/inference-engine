package trace

import (
	"bufio"
	"log"
	"os"
	"sync"
	"time"

	inferencepb "github.com/yashp5/inference-engine/gen"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"
)

type Options struct {
	Model    string // catalog name; header fallback when EngineInfo.model is empty
	Text     bool   // -traceText: keep token text
	Buffer   int    // events per subscriber before it drops (e.g. 1024)
	Workload string // header.workload; the viewer requires it to be nonempty
}

type Tap struct {
	opts   Options
	t0     time.Time
	mu     sync.Mutex
	header []byte // latest header line
	subs   map[*Sub]struct{}
	closed bool
	wg     sync.WaitGroup // file writers
}

type Sub struct {
	C       <-chan []byte
	ch      chan []byte
	dropped int64 // guarded by tap.mu
	tap     *Tap
}

// protojson defaults match the viewer: camelCase, int64 as strings, enum
// names, zero values omitted. Output is one line (spacing may vary).
var marshal = protojson.MarshalOptions{}

func New(opts Options) *Tap {
	if opts.Buffer <= 0 {
		opts.Buffer = 1024
	}
	if opts.Workload == "" {
		opts.Workload = "live traffic"
	}
	return &Tap{opts: opts, t0: time.Now(), subs: map[*Sub]struct{}{}}
}

func (t *Tap) publish(ev *inferencepb.TraceEvent, header bool) {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed || (!header && len(t.subs) == 0) {
		return
	}
	if !header {
		ev.TUs = time.Since(t.t0).Microseconds() // monotonic clock
	}
	line, err := marshal.Marshal(ev)
	if err != nil {
		log.Printf("trace: marshal: %v", err)
		return
	}
	if header {
		t.header = line
	}
	for s := range t.subs {
		t.deliver(s, line)
	}
}

func (t *Tap) deliver(s *Sub, line []byte) {
	if s.dropped > 0 {
		select {
		case s.ch <- gapLine(s.dropped):
			s.dropped = 0
		default:
			s.dropped++
			return
		}
	}
	select {
	case s.ch <- line:
	default:
		s.dropped++
	}
}

func gapLine(n int64) []byte {
	b, _ := marshal.Marshal(&inferencepb.TraceEvent{
		Payload: &inferencepb.TraceEvent_Gap{Gap: &inferencepb.Gap{Dropped: n}},
	})
	return b
}

func (t *Tap) Engine(ev *inferencepb.EngineEvent) {
	if t == nil {
		return
	}
	if info := ev.GetInfo(); info != nil {
		t.session(info)
		return
	}
	// session() still reads Token.Text for the HTTP response: never mutate ev.
	if tok := ev.GetToken(); tok != nil && !t.opts.Text && tok.Text != "" {
		ev = proto.Clone(ev).(*inferencepb.EngineEvent)
		ev.GetToken().Text = ""
	}
	t.publish(&inferencepb.TraceEvent{Payload: &inferencepb.TraceEvent_Engine{Engine: ev}}, false)
}

func (t *Tap) session(info *inferencepb.EngineInfo) {
	model := info.Model
	if model == "" {
		model = t.opts.Model
	}
	t.publish(&inferencepb.TraceEvent{Payload: &inferencepb.TraceEvent_Header{Header: &inferencepb.TraceHeader{
		Version: 1, Source: "go-tap", Policy: info.Policy,
		NSlots: info.NSlots, PerSeqCtx: info.PerSeqCtx, NBatch: info.NBatch,
		Model: model, Workload: t.opts.Workload,
	}}}, true)
}

func (t *Tap) Arrived(id string, maxTokens int, priority int) {
	t.publish(&inferencepb.TraceEvent{Payload: &inferencepb.TraceEvent_Gateway{Gateway: &inferencepb.GatewayEvent{
		Payload: &inferencepb.GatewayEvent_Arrived{Arrived: &inferencepb.Arrived{
			RequestId: id, MaxTokens: int32(maxTokens), Priority: int32(priority),
		}},
	}}}, false)
}

func (t *Tap) Rejected(id, reason string) {
	t.Engine(&inferencepb.EngineEvent{Payload: &inferencepb.EngineEvent_Rejected{
		Rejected: &inferencepb.Rejected{RequestId: id, Reason: reason},
	}})
}

func (t *Tap) Subscribe() (*Sub, []byte) {
	ch := make(chan []byte, t.opts.Buffer)
	s := &Sub{C: ch, ch: ch, tap: t}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		close(ch)
		return s, nil
	}
	t.subs[s] = struct{}{}
	return s, t.header
}

func (s *Sub) Close() {
	t := s.tap
	t.mu.Lock()
	defer t.mu.Unlock()
	if _, ok := t.subs[s]; ok {
		delete(t.subs, s)
		close(s.ch)
	}
}

func (t *Tap) Close() {
	if t == nil {
		return
	}
	t.mu.Lock()
	t.closed = true
	for s := range t.subs {
		delete(t.subs, s)
		close(s.ch)
	}
	t.mu.Unlock()
	t.wg.Wait()
}

// WriteFile records JSONL (-traceFile). It's a subscriber with a big buffer;
// a gap in a file means it fell behind, and the viewer will refuse the file.
func (t *Tap) WriteFile(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	t.opts.Buffer = 1 << 16 // set before Subscribe; only this sub uses it
	sub, header := t.Subscribe()
	t.opts.Buffer = 1024
	t.wg.Add(1)
	go func() {
		defer t.wg.Done()
		defer f.Close()
		w := bufio.NewWriter(f)
		defer w.Flush()
		if header != nil {
			w.Write(header)
			w.WriteByte('\n')
		}
		tick := time.NewTicker(time.Second)
		defer tick.Stop()
		for {
			select {
			case line, ok := <-sub.C:
				if !ok {
					return
				}
				w.Write(line)
				w.WriteByte('\n')
			case <-tick.C:
				w.Flush()
			}
		}
	}()
	return nil
}
