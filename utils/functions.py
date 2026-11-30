import copy


def dict_to_str(src_dict):
    dst_str = ""
    for key in src_dict.keys():
        dst_str += " %s: %.4f " % (key, src_dict[key])
    return dst_str


class Storage(dict):
    """
    Dict-like config container.

    Compatibility goal:
    - Preserve the old project behavior where ordinary missing attributes return False.
    - Fix deepcopy / pickle-related failures by handling Python dunder lookups correctly.
    """
    def __getattr__(self, key):
        # Critical fix:
        # Python internals probe dunder methods such as __deepcopy__, __reduce_ex__, etc.
        # These must raise AttributeError when absent; returning False will make copy/pickle
        # treat a bool as a callable and crash.
        if key.startswith('__') and key.endswith('__'):
            raise AttributeError(key)

        try:
            return self[key] if key in self else False
        except KeyError as k:
            raise AttributeError(k)

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, key):
        try:
            del self[key]
        except KeyError as k:
            raise AttributeError(k)

    def __deepcopy__(self, memo):
        # Explicit deepcopy support so run1.py -> copy.deepcopy(args) works safely.
        copied = Storage()
        memo[id(self)] = copied
        for k, v in self.items():
            copied[k] = copy.deepcopy(v, memo)
        return copied

    def __str__(self):
        return "<" + self.__class__.__name__ + dict.__repr__(self) + ">"
