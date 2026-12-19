package gpubatch

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"
)

var errRefused = errors.New("probe refused")

// TestDrainRetryKeepsTheRealRefusal: the attempt that the deadline cuts short
// answers with a context error. The caller must still get the refusal that
// says why the GPU was not ready (gpu#121 review). Deterministic: the context
// ends inside the second attempt, by the test's own cancel.
func TestDrainRetryKeepsTheRealRefusal(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	calls := 0
	err := drainRetry(ctx, time.Millisecond, func(ctx context.Context) error {
		calls++
		if calls == 1 {
			return errRefused
		}
		cancel() // the deadline strikes during the retry
		return ctx.Err()
	})
	if calls != 2 {
		t.Fatalf("attempts = %d, want 2", calls)
	}
	if !errors.Is(err, errRefused) {
		t.Fatalf("err = %v, want the real refusal (errors.Is)", err)
	}
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want it to match the context error too", err)
	}
}

// TestDrainRetryKeepsTheGateAnswer: the last attempt meets the gate, whose
// answers (ErrWedged here) also wrap the context's error. They must survive
// next to the earlier refusal (gpu#123 review).
func TestDrainRetryKeepsTheGateAnswer(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	calls := 0
	err := drainRetry(ctx, time.Millisecond, func(ctx context.Context) error {
		calls++
		if calls == 1 {
			return errRefused
		}
		cancel()
		return fmt.Errorf("%w (requestDevice): %w", ErrWedged, ctx.Err())
	})
	if !errors.Is(err, ErrWedged) || !errors.Is(err, errRefused) || !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want ErrWedged, the earlier refusal and context.Canceled", err)
	}
	if !strings.Contains(err.Error(), "requestDevice") {
		t.Fatalf("err = %v, want the stuck step named", err)
	}
}

// TestDrainRetryRefusalAtTheDeadline: a real refusal returned just as the
// context ends also matches the context's error, as the doc says.
func TestDrainRetryRefusalAtTheDeadline(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	err := drainRetry(ctx, time.Millisecond, func(context.Context) error {
		cancel()
		return errRefused
	})
	if !errors.Is(err, errRefused) || !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want the refusal and context.Canceled", err)
	}
}

// TestDrainRetryWaitCut: the context ends while waiting between attempts.
func TestDrainRetryWaitCut(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	err := drainRetry(ctx, time.Hour, func(context.Context) error { return errRefused })
	if !errors.Is(err, errRefused) || !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v, want the refusal and the deadline", err)
	}
}

// TestDrainRetryNoRealAnswer: with no real refusal, the context error stands.
func TestDrainRetryNoRealAnswer(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	err := drainRetry(ctx, time.Millisecond, func(ctx context.Context) error { return ctx.Err() })
	if !errors.Is(err, context.Canceled) || errors.Is(err, errRefused) {
		t.Fatalf("err = %v, want context.Canceled only", err)
	}
}

// TestDrainRetrySucceedsAfterRefusals: a refusal is retried until it works.
func TestDrainRetrySucceedsAfterRefusals(t *testing.T) {
	calls := 0
	// A deadline bounds the loop, so a drainRetry that ignored success would
	// fail here with a wrong answer instead of retrying forever.
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	err := drainRetry(ctx, time.Millisecond, func(context.Context) error {
		calls++
		if calls < 3 {
			return errRefused
		}
		return nil
	})
	if err != nil || calls != 3 {
		t.Fatalf("err = %v after %d attempts, want nil after 3", err, calls)
	}
}
