class Singleton:
    """Cache one decorated object per construction key.

    The original implementation kept a single global instance, which made two
    LSMTree directories in one process share the first WAL path.  Keying the
    cache by filename preserves the old same-filename identity guarantee while
    allowing independent database directories and test suites in one process.
    """

    def __init__(self, decorated):
        self._decorated = decorated
        self._instances = {}

    def instance(self, filename):
        try:
            return self._instances[filename]
        except KeyError:
            instance = self._decorated(filename)
            self._instances[filename] = instance
            return instance

    def clear_instances(self):
        for instance in self._instances.values():
            try:
                instance.stream.close()
            except Exception:
                pass
        self._instances.clear()

    def __call__(self):
        raise TypeError('Singletons must be accessed through `instance()`.')

    def __instancecheck__(self, inst):
        return isinstance(inst, self._decorated)


@Singleton
class AppendLog:
    def __init__(self, filename):
        self.filename = filename
        self.stream = open(filename, 'a')

    def write(self, val):
        try:
            self.stream.write(val)
            self.stream.flush()
        except IOError:
            print("The file stream isn't currently open")

    def clear(self):
        self.stream.close()
        # Clearing the stream should clear the current file contents
        self.stream = open(self.filename, 'w')

    def close(self):
        try:
            self.stream.flush()
        finally:
            self.stream.close()
