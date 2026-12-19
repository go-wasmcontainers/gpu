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
// When ctx ends, the error returned matches the context's error AND the real
// answers with errors.Is. Of the attempts' refusals only the latest one is kept
// (an earlier one is replaced by a later one, not accumulated), so the error
// carries these answers:
//   - the last attempt's own error (a gate answer such as ErrWaitTimeout or
//     "requestDevice did not settle" wraps the context's error, and says why
//     the drain stopped; ErrWedged does too, except when the gate was already
//     wedged on entry, where Acquire returns it without one: if the context
//     ends just after, the context's error is added beside it and the
//     earlier refusal is dropped);
//   - the last earlier refusal that was not the context's own, when the last
//     attempt's error wraps the context's error, whether it only reports the
//     deadline or is a gate answer that carries it, so the cause is not
//     reduced to "context deadline exceeded" (the error then carries two
//     answers, the earlier refusal and the last attempt's);
//   - the context's error, also when the last attempt was a real refusal
//     returned just as the context ended.
//
// If no attempt ever got a real answer, the context's error is returned as it
// is.
func drainRetry(ctx context.Context, wait time.Duration, once func(context.Context) error) error {
	var last error // the last refusal that was not the context's own
	for {
		err := once(ctx)
		if err == nil {
			return nil
		}
		if cerr := ctx.Err(); cerr != nil {
			if !errors.Is(err, cerr) {
				return fmt.Errorf("%w (drain ended: %w)", err, cerr)
			}
			if last != nil {
				return fmt.Errorf("%w (last attempt: %w)", last, err)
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
