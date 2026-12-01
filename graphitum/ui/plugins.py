"""Plugins: each .py file in the plugins folder may define COMMANDS = {"Menu text": function(app)}."""
import importlib.util
import os

FOLDER = os.environ.get("GRAPHITUM_PLUGINS") or os.path.join(os.path.expanduser("~"), "Graphitum", "plugins")


def load(folder=None):
    """Return [(menu text, function or None, error or None)], one bad file never stops the others."""
    folder, out = folder or FOLDER, []
    if not os.path.isdir(folder):
        return out
    for fn in sorted(os.listdir(folder)):
        if not fn.endswith(".py") or fn.startswith("_"):
            continue
        try:
            spec = importlib.util.spec_from_file_location(f"graphitum_plugin_{fn[:-3]}", os.path.join(folder, fn))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            commands = getattr(mod, "COMMANDS", None)
            if not isinstance(commands, dict) or not all(callable(f) for f in commands.values()):
                raise ValueError('needs COMMANDS = {"Menu text": function(app)}')
            out += [(str(text), f, None) for text, f in commands.items()]
        except Exception as ex:  # a broken plugin is shown in the menu, never fatal
            out.append((fn, None, f"{type(ex).__name__}: {ex}"))
    return out
