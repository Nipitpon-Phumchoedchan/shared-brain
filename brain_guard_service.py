"""Supported entrypoint for the Shared Brain service, UI and command line."""
import brain
import sys
from brain_guard_runtime import install

install(brain)

if __name__=='__main__':
    brain.main(sys.argv[1:])
