"""relocate_fixups.py <pyenv> -- make a packed fea env independent of its path.

Run by pack_into_qbraid_env.sh (step 3). Idempotent. What it does:
  * every Python script in <pyenv>/bin gets a self-locating /bin/sh trampoline
        #!/bin/sh
        '''exec' "$(dirname -- "$(realpath -- "$0")")/python3" "$0" "$@" #'''
    so console scripts (trimesh, f2py, pyside6-*, jupyter, pip ...) run the
    env's interpreter wherever the env lives. Conda wrote the build prefix
    (/tmp/fea-build/env/bin/python) into these, and its long-path form
    (#!/bin/sh + '''exec' "<prefix>/python3.12") is missed by a plain
    first-line sed. The trampoline is valid Python too, so a later shebang
    rewrite by `qbraid envs install` can't break it;
  * bin/qt6.conf (absolute conda prefix) is rewritten with relative paths;
  * stray *.tmp files are removed.
"""
import os
import sys

TRAMP = "#!/bin/sh\n'''exec' \"$(dirname -- \"$(realpath -- \"$0\")\")/python3\" \"$0\" \"$@\" #'''\n"

QT_CONF = """[Paths]
Prefix = ..
Libraries = lib
LibraryExecutables = lib/qt6
Binaries = lib/qt6/bin
Plugins = lib/qt6/plugins
QmlImports = lib/qt6/qml
ArchData = lib/qt6
Data = share/qt6
Translations = share/qt6/translations
"""


def fix_script(path):
    with open(path, "rb") as f:
        head = f.read(4)
        if not head.startswith(b"#!"):
            return False
        f.seek(0)
        data = f.read()
    if b"\0" in data[:4096]:
        return False
    try:
        text = data.decode()
    except UnicodeDecodeError:
        return False
    lines = text.split("\n")
    first = lines[0]
    if first.startswith("#!") and "python" in first and not first.startswith("#!/bin/sh"):
        body = lines[1:]
    elif first == "#!/bin/sh" and len(lines) > 1 and lines[1].startswith("'''exec'") and "python" in lines[1]:
        body = lines[2:]
        if body and body[0] == "' '''":  # pip's 3-line variant
            body = body[1:]
    else:
        return False
    new = TRAMP + "\n".join(body)
    if new == text:
        return False
    with open(path, "w") as f:
        f.write(new)
    return True


def main(pyenv):
    bindir = os.path.join(pyenv, "bin")
    n = 0
    for name in sorted(os.listdir(bindir)):
        p = os.path.join(bindir, name)
        if name.endswith(".tmp") and os.path.isfile(p):
            os.remove(p)
            continue
        if os.path.islink(p) or not os.path.isfile(p):
            continue
        if name == "qt6.conf":
            with open(p, "w") as f:
                f.write(QT_CONF)
            continue
        if name.startswith("activate"):
            continue
        n += fix_script(p)
    print("python scripts made relocatable:", n)


if __name__ == "__main__":
    main(sys.argv[1])
