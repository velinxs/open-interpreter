import importlib.util
import sys
import threading
import types

# Attributes answered from the placeholder itself, without executing the real
# import. Traceback printers and other introspection touch exactly these
# (__file__ via inspect.getmodule, etc.). If answering them triggered the
# real import, a module that cannot load (e.g. pynput with no display) would
# detonate inside the printer and bury the original error. Everything else
# performs the real import. Internal helpers must also bypass the load.
_LAZY_SAFE_ATTRS = frozenset(
    {
        "__file__",
        "__path__",
        "__name__",
        "__spec__",
        "__loader__",
        "__package__",
        "_load_real",
        "_real_error",
        "_load_lock",
    }
)


# Which optional extra ships each package, so the error can name the command
# that fixes it instead of leaving the reader to search pyproject.toml.
_PROVIDING_EXTRA = {
    "cv2": "os",
    "plyer": "os",
    "pyautogui": "os",
    "pytesseract": "os",
    "pywinctl": "os",
    "screeninfo": "os",
    "timm": "os",
    "easyocr": "local",
    "torch": "local",
    "transformers": "local",
}


class MissingModuleError(AttributeError):
    """Raised when code uses an optional package that is not installed.

    An AttributeError rather than an ImportError, for two reasons.

    Introspection probes objects with `getattr(obj, name, default)`, and
    getattr's default only swallows AttributeError — so an ImportError here
    turns every such probe into a crash. inspect.iscoroutinefunction does
    exactly that (`getattr(f, "_is_coroutine_marker", None)`), which alone is
    enough to break unittest.mock.patch on a module that is merely absent.
    Subclassing both is not an option: ImportError and AttributeError have
    incompatible instance layouts, so the class statement itself fails.

    It is also what callers already handle. Before this, a missing optional
    package was None and its use raised AttributeError; keeping that type means
    the message improves without any caller's except clause changing meaning.
    """


class _MissingModule(types.ModuleType):
    """Stands in for an optional package that is not installed.

    Returning None made every use fail several frames away from the cause:
    `toolbox.display.info()` reported "'NoneType' object has no attribute
    'get_monitors'", which names neither the missing package nor the fix, so
    the failure read as an interpreter bug. A model shown that spent a dozen
    turns probing and then tried to pip-install into the wrong environment.

    Falsy on purpose, so the `if not module:` guard a caller writes to disable
    a feature keeps working — the one thing the None return did well.
    """

    def __bool__(self):
        return False

    def __getattr__(self, attr):
        # Dunder lookups are pure introspection — repr() reads __file__ and
        # __spec__, copy and pickle ask for __reduce__ — and there is no use to
        # explain, so answer them as a plain missing attribute without building
        # a message. Everything else raises MissingModuleError, which is also
        # an AttributeError so that `getattr(mod, name, default)` probes still
        # get their default instead of blowing up.
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)

        name = object.__getattribute__(self, "__name__")
        extra = _PROVIDING_EXTRA.get(name)
        fix = (
            f"Install it with: pip install 'open-interpreter[{extra}]'"
            if extra
            else f"Install it with: pip install {name}"
        )
        raise MissingModuleError(
            f"'{name}' is not installed, so {name}.{attr} is unavailable.\n{fix}"
        )


class _LazyPlaceholder(types.ModuleType):
    """Module placeholder that imports the real module on first real use.

    Introspection attributes (see _LAZY_SAFE_ATTRS) are served from the
    already-known spec without executing anything, so incidental touches
    never trigger — or choke on — the real import. The first real attribute
    access executes the import; if that fails, the placeholder is restored
    in sys.modules, the error is cached, and every later real use re-raises
    the original error.
    """

    def _load_real(self):
        """Execute the real import and return the real module."""
        name = self.__name__
        with self._load_lock:
            current = sys.modules.get(name)
            if current is not None and current is not self:
                return current  # Someone loaded it for real meanwhile.
            if self._real_error is not None:
                raise self._real_error
            try:
                real = importlib.util.module_from_spec(self.__spec__)
                sys.modules[name] = real
                self.__spec__.loader.exec_module(real)
            except Exception as exc:
                # Restore the placeholder so introspection stays safe and the
                # next real use re-raises this same error.
                sys.modules[name] = self
                self._real_error = exc
                raise
            return real

    def __getattribute__(self, attr):
        if attr in _LAZY_SAFE_ATTRS:
            return object.__getattribute__(self, attr)
        return getattr(object.__getattribute__(self, "_load_real")(), attr)


def lazy_import(name, optional=True):
    """Lazily import a module, specified by the name. Useful for optional packages, to speed up startup times.

    Returns a placeholder that performs the real import on first real use.
    Merely inspecting it (e.g. __file__ during traceback rendering) never
    executes the import, so a module that fails to load cannot break
    unrelated error reporting. Using it raises the real import error.
    """
    # Check if module is already imported
    if name in sys.modules:
        return sys.modules[name]

    # Find the module specification from the module name
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        if optional:
            # Not an error here — importing the interpreter must not fail over
            # an optional package — but not None either, because None defers
            # the failure to a frame that cannot explain it. The placeholder
            # stays quiet until something actually uses the module, then says
            # what is missing and how to install it.
            return _MissingModule(name)
        else:
            raise ImportError(f"Module '{name}' cannot be found")

    # Placeholder with correct metadata; real import happens on first real use.
    module = importlib.util.module_from_spec(spec)
    module.__class__ = _LazyPlaceholder
    module._real_error = None
    module._load_lock = threading.RLock()
    sys.modules[name] = module

    return module
