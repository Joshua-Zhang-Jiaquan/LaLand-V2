"""Use the established external permit, source and private receipt CLI."""

from confirmation_training.binding import bind
from projection_profile import __main__ as shell
from . import driver, evidence

main = bind(shell.main, driver=driver, evidence=evidence)


if __name__ == "__main__":
    main()
