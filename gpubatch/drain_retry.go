package gpubatch

import (
	"context"
	"errors"
	"fmt"
	"time"
)

// drainRetry calls once until it succeeds or ctx ends, waiting wait between
// two attempts. A refusal is retried: the probe being refused is itself the
// sign that the GPU has not drained.
//
// When ctx ends, the error returned is the last REAL refusal, never only the
// context's error: an attempt cut short by the deadline answers with a
// context error that says nothing about why the GPU was not ready. The
// returned error still matches that refusal with errors.Is, and also the
// context's error. If no attempt ever got a real answer, the context's error
// is returned as it is.
func drainRetry(ctx context.Context, wait time.Duration, once func(context.Context) error) error {
	var last error // the last refusal that was not the context's own
	for {
		err := once(ctx)
		if err == nil {
			return nil
		}
		if cerr := ctx.Err(); cerr != nil {
			if last != nil && errors.Is(err, cerr) {
				return fmt.Errorf("%w (drain ended: %w)", last, cerr)
			}
			return err
		}
		last = err
		select {
		case <-ctx.Done():
			return fmt.Errorf("%w (drain ended: %w)", last, ctx.Err())
		case <-time.After(wait):
		}
	}
}
