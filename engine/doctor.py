"""Looks at this computer and says in plain words what is missing. Uses nothing but Python itself, and runs on old versions too."""
import json, os, platform, shutil, socket, subprocess, sys

def run(*a):
    try: return subprocess.run(a, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception: return ""

def explain(x):
    """An error in words that say what to do next."""
    t = (type(x).__name__ + ": " + str(x)); s = t.lower()
    for keys, say in [
        (("no space left", "errno 28"), "The disk is full. Free about 12 GB, then run ./start again. It carries on where it stopped."),
        (("out of memory", "mps backend out", "cannot allocate"), "There isn't enough free memory. Close other apps, or restart the computer, then run ./start again."),
        (("401", "403 client", "gated", "access to model"), "Hugging Face wants you to sign in or accept something on the model's page first. That step is yours: open the page, read it, and run ./start again."),
        (("connectionerror", "maxretry", "name or service", "nodename nor", "timed out", "offline", "couldn't connect", "localentrynotfound", "proxyerror"), "It couldn't reach huggingface.co. Check the internet connection, then run ./start again. It carries on where it stopped."),
        (("modulenotfounderror", "no module named"), "A part is missing from the set-up. Run ./start --repair to put it back."),
        (("unrecognized model", "model type `dory", "does not recognize this architecture"), "The Transformers package is too old for this model. Run ./start --repair to update it."),
        (("address already in use", "errno 48", "errno 98"), "It is already running in another window. Close that window, or use the app that is open."),
        (("don't match this engine",), "The model's files have changed since this engine was written. Send this message back: " + str(x))]:
        if any(k in s for k in keys): return say
    return "I don't know this one. Send this line back: " + t[:400]

def look(model="dory1", home=None, py=None):
    """A list of (ok, what, what to do). ok is True, False, or None for a warning."""
    out, mac = [], platform.system() == "Darwin"; home = home or os.path.expanduser("~/.cache/huggingface")
    v = py or sys.version_info[:2]
    out.append((v >= (3, 10), "Python %d.%d" % tuple(v[:2]), "Install Python 3.12 from python.org, then run ./start again."))
    node = run("node", "--version"); n = int(node.lstrip("v").split(".")[0]) if node[1:2].isdigit() else 0
    out.append((n >= 20, "Node " + (node.lstrip("v") or "is missing"), "Install the LTS version from nodejs.org, then run ./start again."))
    if mac:
        chip = platform.machine() == "arm64" or run("sysctl", "-n", "hw.optional.arm64") == "1"
        out.append((True if chip else None, "Apple chip" if chip else "Intel Mac", "It will work, but very slowly. A Mac with an M chip is much better."))
        if chip and platform.machine() != "arm64": out.append((False, "Python runs in Intel mode", "Install the universal Python from python.org, then run ./start again."))
        ver = platform.mac_ver()[0]; big = int(ver.split(".")[0] or 0) if ver else 0
        out.append((True if big >= 14 else None, "macOS " + (ver or "version unknown"), "Dory needs macOS 14 or later to use the graphics chip. Without it, expect slow answers."))
    gb = int(run("sysctl", "-n", "hw.memsize") or 0) / 2 ** 30 if mac else (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30 if hasattr(os, "sysconf") else 0)
    if gb: out.append((True if gb >= 15.5 else None if gb >= 11 else False, "%.0f GB of memory" % gb, "Dory 4B needs about 9 GB for itself. %s" % ("Close other apps first." if gb >= 11 else "This computer is too small for it. ./start small runs the small looped model and the truth store.")))
    have = os.path.isdir(home) and any(("Dory%s.0-4B" % model[-1:]) in d for _, ds, _ in os.walk(home) for d in ds)
    free = shutil.disk_usage(os.path.expanduser("~")).free / 2 ** 30; want = 6 if have else 15
    out.append((free >= want, "%.0f GB free on the disk" % free, "Free up space until there are %d GB, then run ./start again." % want))
    for port, who in ((7420, "the app"), (8765, "the engine")):
        with socket.socket() as s: s.settimeout(.3); busy = s.connect_ex(("127.0.0.1", port)) == 0
        if busy: out.append((False, "Something already uses the place for " + who, "Close the other window that runs Recursive Latent Space, then run ./start again."))
    return out

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]; rows = look(args[0] if args else "dory1")
    if "small" in args: rows = [r for r in rows if "memory" not in r[1] and "disk" not in r[1] and "engine" not in r[1]]
    if "--json" in sys.argv: print(json.dumps(rows))
    else:
        for ok, what, todo in rows: print(("  OK       " if ok else "  Careful  " if ok is None else "  Fix this ") + what + ("" if ok else ". " + todo))
    sys.exit(1 if any(r[0] is False for r in rows) else 0)
