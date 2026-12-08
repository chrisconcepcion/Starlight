package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"syscall"
	"time"
)

var memFaultRe = regexp.MustCompile(`Memory access fault by GPU node-(\d+)[^\r\n]*? on address (0x[0-9a-fA-F]+)\.?(?: Reason: ([^\r\n]*))?`)

var kfdRoot = "/"

var kfdOpen = func() error {
	self, err := os.Executable()
	if err != nil {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), kfdProbeTimeout)
	defer cancel()
	return kfdProbeResult(kfdProbeCmd(ctx, self).Run())
}

var kfdProbeTimeout = 10 * time.Second

var kfdProbeCmd = func(ctx context.Context, self string) *exec.Cmd {
	return exec.CommandContext(ctx, self, "--kfd-probe")
}

const (
	kfdProbeExitEINVAL = 3
	kfdProbeExitOther  = 4
)

func kfdProbeResult(err error) error {
	if err == nil {
		return nil
	}
	var ee *exec.ExitError
	if errors.As(err, &ee) {
		switch ee.ExitCode() {
		case kfdProbeExitEINVAL:
			return &os.PathError{Op: "open", Path: "/dev/kfd", Err: syscall.EINVAL}
		case kfdProbeExitOther:
			return &os.PathError{Op: "open", Path: "/dev/kfd", Err: errors.New("the probe child could not open it")}
		}
	}
	return fmt.Errorf("the /dev/kfd probe did not finish: %w", err)
}

func kfdProbeMain() int {
	f, err := os.OpenFile("/dev/kfd", os.O_RDWR, 0)
	if err == nil {
		_ = f.Close()
	}
	code := kfdProbeExitCode(err)
	if code == kfdProbeExitOther {
		fmt.Fprintln(os.Stderr, err)
	}
	return code
}

func kfdProbeExitCode(err error) int {
	switch {
	case err == nil, errors.Is(err, os.ErrNotExist):
		return 0
	case errors.Is(err, syscall.EINVAL):
		return kfdProbeExitEINVAL
	}
	return kfdProbeExitOther
}

var vendorOfEngine = engineVendor

type chipFault struct {
	Node   int
	Card   int
	Addr   string
	Reason string
}

func computeNodes(root string) []int {
	var out []int
	nodes, _ := filepath.Glob(filepath.Join(root, "sys/class/kfd/kfd/topology/nodes/*"))
	sort.Slice(nodes, func(i, j int) bool { return nodeNum(nodes[i]) < nodeNum(nodes[j]) })
	for _, n := range nodes {
		num := nodeNum(n)
		if num < 0 {
			continue
		}
		if kfdProps(filepath.Join(n, "properties"))["simd_count"] == 0 {
			continue
		}
		out = append(out, num)
	}
	return out
}

func chipFaultIn(text, root string) *chipFault {
	ms := memFaultRe.FindAllStringSubmatch(text, -1)
	if len(ms) == 0 {
		return nil
	}
	m := ms[len(ms)-1]
	node, _ := strconv.Atoi(m[1])
	cf := &chipFault{Node: node, Card: -1, Addr: m[2], Reason: m[3]}
	for i, n := range computeNodes(root) {
		if n == node {
			cf.Card = i
			break
		}
	}
	return cf
}

func (c *chipFault) Plain() string {
	who := fmt.Sprintf("a card (the driver's compute node %d)", c.Node)
	if c.Card >= 0 {
		who = fmt.Sprintf("card %d", c.Card)
	}
	why := ""
	if c.Reason != "" {
		why = fmt.Sprintf(" (%s)", c.Reason)
	}
	return fmt.Sprintf("%s crashed: it refused a memory access of the engine at address %s%s and the engine stopped with it.  The driver usually cannot bring a crashed card back: "+
		"if the next start does not work, restart the machine.", who, c.Addr, why)
}

func chipFaultInLog(logPath, root string) *chipFault {
	f, err := os.Open(logPath)
	if err != nil {
		return nil
	}
	defer f.Close()
	const tail = 64 << 10
	if fi, err := f.Stat(); err == nil && fi.Size() > tail {
		_, _ = f.Seek(fi.Size()-tail, io.SeekStart)
	}
	b, _ := io.ReadAll(f)
	return chipFaultIn(string(b), root)
}

func kfdLockedMessage() string {
	if os.Getenv("LAUNCHER_NO_KFD_PROBE") != "" {
		return ""
	}
	if err := kfdOpen(); err != nil && errors.Is(err, syscall.EINVAL) {
		return "the cards do not answer: the driver refuses to open /dev/kfd (error EINVAL).  That is what a crashed card leaves behind (the driver could not reset it), and no engine can use " +
			"any card until the machine is restarted.  Restart the machine, then start the engine again."
	}
	return ""
}
