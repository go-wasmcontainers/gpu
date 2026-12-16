package gpubatch

import (
	"context"
	"errors"
	"testing"
	"time"
)

// TestAdapterGateSerialises: while one request holds the gate, another waits,
// and a waiter whose context ends gives up instead of hanging.
func TestAdapterGateSerialises(t *testing.T) {
	rel, err := acquireAdapter(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if _, err := acquireAdapter(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("second acquire while held: err = %v, want deadline exceeded", err)
	}
	rel()
	rel2, err := acquireAdapter(context.Background())
	if err != nil {
		t.Fatalf("acquire after release: %v", err)
	}
	rel2()
}
