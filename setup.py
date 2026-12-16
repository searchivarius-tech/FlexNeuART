#!/usr/bin/env python
from pathlib import Path
import subprocess
import sys

from setuptools import find_packages, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.editable_wheel import editable_wheel


ROOT_DIR_NAME = "flexneuart"
PROJECT_ROOT = Path(__file__).resolve().parent

# Keep the version in sync with pom.xml. Load it without importing FlexNeuART.
sys.path.insert(0, str(PROJECT_ROOT / ROOT_DIR_NAME))
from version import __version__
sys.path.pop(0)


def build_java_and_scripts():
    log = PROJECT_ROOT / "build.log"
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(["./build_main.sh"], cwd=PROJECT_ROOT,
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Java and scripts build failed. See {log}")


class FlexNeuARTWheel(bdist_wheel):
    def run(self):
        build_java_and_scripts()
        super().run()


class FlexNeuARTEditableWheel(editable_wheel):
    def run(self):
        build_java_and_scripts()
        super().run()


requirements = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
jar_file = f"resources/jars/FlexNeuART-{__version__}-fatjar.jar"
EXCLUDE_DIRS = "build data dist lemur-code* lib scripts src target testdata trec_eval*".split()

setup(
    name=ROOT_DIR_NAME,
    version=__version__,
    description='FlexNeuART (flex-noo-art) is a Flexible classic and NeurAl Retrieval Toolkit',
    python_requires='>=3.10',
    author="Leonid Boytsov",
    author_email="leo@boytsov.info",
    long_description=(PROJECT_ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type='text/markdown',
    # We want to distribute source code as well
    # see https://setuptools.readthedocs.io/en/latest/userguide/miscellaneous.html#setting-the-zip-safe-flag
    zip_safe=False,
    scripts=['flexneuart_install_extra.sh', 'install_extra_flexneuart_main.sh'],
    packages=find_packages(exclude=EXCLUDE_DIRS),
    package_data={ROOT_DIR_NAME: [jar_file, 'resources/extra/scripts.tar.gz']},
    cmdclass={"bdist_wheel": FlexNeuARTWheel, "editable_wheel": FlexNeuARTEditableWheel},
    install_requires=[line for line in requirements if line.strip() and not line.startswith(("#", "git+"))],
)
