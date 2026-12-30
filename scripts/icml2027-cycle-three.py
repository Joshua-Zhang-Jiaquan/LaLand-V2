"""Prepare or preview one private cycle-three wave, or submit one reviewed worker."""

from pathlib import Path
import runpy
from confirmation_training.binding import bind
from cycle_three.campaign import VERSION
from cycle_three.operator import execute
from cycle_three.review import prepare

prior = runpy.run_path(str(Path(__file__).with_name("icml2027-cycle-two.py")))
operate = bind(prior["operate"], VERSION=VERSION, execute=execute)
main = bind(prior["main"], operate=operate, prepare=prepare, __doc__=__doc__)

if __name__ == "__main__":
    main()
