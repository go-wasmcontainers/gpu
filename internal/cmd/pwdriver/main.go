// Command pwdriver prints the Playwright driver version that a playwright-go
// module version embeds: playwright-go v0.MMNN.P embeds driver 1.MM.N
// (v0.6201.1 -> 1.62.1, v0.6401.0 -> 1.64.1). CI derives the driver it
// downloads from go.mod with it, so a playwright-go bump can never leave the
// driver behind (gpu#19). Anything that is not exactly that form is refused
// with exit status 1, instead of yielding an empty or wrong driver version
// (gpu#102).
package main

import (
	"fmt"
	"io"
	"os"
	"regexp"
)

var osExit = os.Exit

var versionRe = regexp.MustCompile(`^v0\.([0-9]{2})([0-9]{2})\.([0-9]+)$`)

// driverVersion returns the driver version of a playwright-go version.
func driverVersion(v string) (string, error) {
	m := versionRe.FindStringSubmatch(v)
	if m == nil {
		return "", fmt.Errorf("pwdriver: %q is not a playwright-go version v0.MMNN.P", v)
	}
	// The pattern guarantees two digits: no parse error is possible.
	minor := int(m[2][0]-'0')*10 + int(m[2][1]-'0')
	return fmt.Sprintf("1.%s.%d", m[1], minor), nil
}

func run(args []string, out, errw io.Writer) int {
	if len(args) != 1 {
		fmt.Fprintln(errw, "usage: pwdriver <playwright-go version, e.g. v0.6401.0>")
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
