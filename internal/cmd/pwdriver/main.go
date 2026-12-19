// Command pwdriver prints the Playwright driver version that a playwright-go
// module embeds. It reads it from the module's own source: the constant
// playwrightCliVersion in run.go of the directory given as its argument (CI
// passes `go list -m -f '{{.Dir}}' github.com/mxschmitt/playwright-go`).
//
// The version number of the module does NOT determine it: v0.6100.0 embeds
// 1.61.1 and v0.4902.0 embeds 1.49.1, not the 1.61.0 and 1.49.2 that a rule
// "v0.MMNN.P -> 1.MM.N" would give. So the constant is the only source, and
// anything that does not look like it is refused with exit status 1 (a
// moved constant or a changed layout fails the step loudly instead of
// yielding an empty or wrong driver version, gpu#19, gpu#102).
package main

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
)

var osExit = os.Exit

var cliVersionRe = regexp.MustCompile(`(?m)^\s*playwrightCliVersion\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"\s*$`)

// driverVersion returns the driver version embedded by the module at dir.
func driverVersion(dir string) (string, error) {
	if dir == "" {
		// `go list -m -f '{{.Dir}}'` prints an empty line for a module that
		// is not downloaded: refuse it rather than read ./run.go.
		return "", fmt.Errorf("pwdriver: empty module directory (module not downloaded?)")
	}
	src, err := os.ReadFile(filepath.Join(dir, "run.go"))
	if err != nil {
		return "", fmt.Errorf("pwdriver: %w", err)
	}
	m := cliVersionRe.FindAllSubmatch(src, 2)
	if len(m) != 1 {
		return "", fmt.Errorf("pwdriver: %s: want exactly one playwrightCliVersion = \"X.Y.Z\", found %d", filepath.Join(dir, "run.go"), len(m))
	}
	return string(m[0][1]), nil
}

func run(args []string, out, errw io.Writer) int {
	if len(args) != 1 {
		fmt.Fprintln(errw, "usage: pwdriver <playwright-go module directory>")
		return 2
	}
	d, err := driverVersion(args[0])
	if err != nil {
		fmt.Fprintln(errw, err)
		return 1
	}
	fmt.Fprintln(out, d)
	return 0
}

func main() { osExit(run(os.Args[1:], os.Stdout, os.Stderr)) }
