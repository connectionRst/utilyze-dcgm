//go:build !linux

package dcgm

import "errors"

// ErrNotLocated is returned when libdcgm cannot be found on the host.
var ErrNotLocated = errors.New("DCGM is only available on linux")

// EnsureLocated is a no-op on non-linux platforms.
func EnsureLocated() error { return nil }

// LibPath returns the located absolute path ("" if not found).
func LibPath() string { return "" }
