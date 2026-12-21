package trace

import (
	"testing"
	"time"

	inferencepb "github.com/yashp5/inference-engine/gen"
	"google.golang.org/protobuf/encoding/protojson"
)

func decode(t *testing.T, line []byte) *inferencepb.TraceEvent {
	t.Helper()
	ev := &inferencepb.TraceEvent{}
	if err := protojson.Unmarshal(line, ev); err != nil {
		t.Fatalf("bad line %s: %v", line, err)
	}
	return ev
}

func stats(step int64) *inferencepb.EngineEvent {
	return &inferencepb.EngineEvent{Payload: &inferencepb.EngineEvent_Stats{Stats: &inferencepb.StepStats{Step: step}}}
}

func info() *inferencepb.EngineEvent {
	return &inferencepb.EngineEvent{Payload: &inferencepb.EngineEvent_Info{Info: &inferencepb.EngineInfo{
		Policy: "continuous", NSlots: 8, PerSeqCtx: 512, NBatch: 512}}}
}

func TestSubscribeStartsWithLatestHeader(t *testing.T) {
	tap := New(Options{Model: "m"})
	tap.Engine(info())
	sub, header := tap.Subscribe()
	defer sub.Close()
	h := decode(t, header).GetHeader()
	if h == nil || h.Policy != "continuous" || h.Model != "m" || h.Workload == "" || h.Version != 1 {
		t.Fatalf("header = %v", h)
	}
	tap.Engine(stats(1))
	if got := decode(t, <-sub.C).GetEngine().GetStats().GetStep(); got != 1 {
		t.Fatalf("step = %d", got)
	}
}

func TestSlowSubscriberNeverBlocksAndGetsAGap(t *testing.T) {
	tap := New(Options{Buffer: 2})
	sub, _ := tap.Subscribe()
	defer sub.Close()

	done := make(chan struct{})
	go func() {
		for i := int64(1); i <= 10; i++ {
			tap.Engine(stats(i))
		}
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("publish blocked on a full subscriber")
	}

	for want := int64(1); want <= 2; want++ { // what fit in the buffer
		if got := decode(t, <-sub.C).GetEngine().GetStats().GetStep(); got != want {
			t.Fatalf("step = %d, want %d", got, want)
		}
	}
	tap.Engine(stats(11))
	if gap := decode(t, <-sub.C).GetGap(); gap == nil || gap.Dropped != 8 {
		t.Fatalf("gap = %v, want dropped 8", gap)
	}
	if got := decode(t, <-sub.C).GetEngine().GetStats().GetStep(); got != 11 {
		t.Fatalf("after the gap: step %d", got)
	}
}

func TestTokenTextStrippedWithoutMutatingTheEvent(t *testing.T) {
	tap := New(Options{})
	sub, _ := tap.Subscribe()
	defer sub.Close()
	ev := &inferencepb.EngineEvent{Payload: &inferencepb.EngineEvent_Token{Token: &inferencepb.Token{RequestId: "r", Text: "hi"}}}
	tap.Engine(ev)
	if got := decode(t, <-sub.C).GetEngine().GetToken(); got.Text != "" || got.RequestId != "r" {
		t.Fatalf("published token = %v", got)
	}
	if ev.GetToken().Text != "hi" {
		t.Fatal("the caller's event was mutated; session() needs that text")
	}
}

func TestTimesNeverGoBackwards(t *testing.T) {
	tap := New(Options{})
	sub, _ := tap.Subscribe()
	defer sub.Close()
	for i := range int64(50) {
		tap.Engine(stats(i))
	}
	var last int64
	for range 50 {
		us := decode(t, <-sub.C).TUs
		if us < last {
			t.Fatalf("t_us went from %d to %d", last, us)
		}
		last = us
	}
}

func TestNilTapAndClose(t *testing.T) {
	var off *Tap
	off.Engine(info()) // must not panic
	off.Arrived("r", 4, 1)
	off.Rejected("r", "x")
	off.Close()

	tap := New(Options{})
	sub, _ := tap.Subscribe()
	tap.Close()
	if _, ok := <-sub.C; ok {
		t.Fatal("subscription still open after Close")
	}
	sub.Close() // safe after the tap closed it
}
