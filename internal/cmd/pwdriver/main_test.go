package main

import (
	"bytes"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"testing"
)

func module(t *testing.T, runGo string) string {
	t.Helper()
	d := t.TempDir()
	if err := os.WriteFile(filepath.Join(d, "run.go"), []byte(runGo), 0o644); err != nil {
		t.Fatal(err)
	}
	return d
}

// The version comes from the constant, not from the module version: these
// are the layouts of v0.6100.0 (1.61.1) and v0.4902.0 (1.49.1), which the
// old arithmetic rule got wrong.
func TestDriverVersionReadsTheConstant(t *testing.T) {
	for want, src := range map[string]string{
		"1.61.1": "package playwright\n\nconst (\n\tplaywrightCliVersion = \"1.61.1\"\n\tother = \"9.9.9\"\n)\n",
		"1.49.1": "package playwright\n\nconst (\n\tplaywrightCliVersion = \"1.49.1\"\n)\n",
	} {
		got, err := driverVersion(module(t, src))
		if err != nil || got != want {
			t.Errorf("driverVersion = %q, %v; want %q", got, err, want)
		}
	}
}

// A missing, moved, duplicated or malformed constant is refused, none yields
// a driver version.
func TestDriverVersionRefusesTwoConstants(t *testing.T) {
	src := "package playwright\nconst (\n\tplaywrightCliVersion = \"1.61.1\"\n\tplaywrightCliVersion = \"1.61.2\"\n)\n"
	if got, err := driverVersion(module(t, src)); err == nil {
		t.Errorf("driverVersion = %q, want an error", got)
	}
}

// The error of an unreadable run.go is the one reported, not a count.
func TestDriverVersionReportsAnUnreadableFile(t *testing.T) {
	_, err := driverVersion(t.TempDir())
	if !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("err = %v, want it to wrap fs.ErrNotExist", err)
	}
}

// An empty directory (a module that is not downloaded) never falls back to
// the working directory: run.go there would otherwise be read.
func TestDriverVersionRefusesAnEmptyDirectory(t *testing.T) {
	t.Chdir(module(t, "package playwright\nconst (\n\tplaywrightCliVersion = \"1.64.1\"\n)\n"))
	if got, err := driverVersion(""); err == nil {
		t.Errorf("driverVersion(\"\") = %q, want an error", got)
	}
}

func TestDriverVersionRefuses(t *testing.T) {
	for name, src := range map[string]string{
		"malformed": "package playwright\nconst (\n\tplaywrightCliVersion = \"1.6x.1\"\n)\n",
		"empty":     "package playwright\nconst (\n\tplaywrightCliVersion = \"\"\n)\n",
		"absent":    "package playwright\n",
	} {
		if got, err := driverVersion(module(t, src)); err == nil {
			t.Errorf("%s: driverVersion = %q, want an error", name, got)
		}
	}
}

// The argument count is checked first, before anything is read.
func TestRunArgumentCount(t *testing.T) {
	var out, errw bytes.Buffer
	d := module(t, "package playwright\nconst (\n\tplaywrightCliVersion = \"1.64.1\"\n)\n")
	if c := run([]string{d, d}, &out, &errw); c != 2 || out.Len() != 0 {
		t.Fatalf("two args: run = %d, %q, want 2", c, out.String())
	}
	if c := run(nil, &out, &errw); c != 2 {
		t.Fatalf("no args: run = %d, want 2", c)
	}
}

func TestRun(t *testing.T) {
	d := module(t, "package playwright\nconst (\n\tplaywrightCliVersion = \"1.64.1\"\n)\n")
	var out, errw bytes.Buffer
	if c := run([]string{d}, &out, &errw); c != 0 || out.String() != "1.64.1\n" || errw.Len() != 0 {
		t.Fatalf("run = %d, %q, %q", c, out.String(), errw.String())
	}
	out.Reset()
	if c := run([]string{t.TempDir()}, &out, &errw); c != 1 || out.Len() != 0 || errw.Len() == 0 {
		t.Fatalf("unreadable: run = %d, %q, %q", c, out.String(), errw.String())
	}
}
