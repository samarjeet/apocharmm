#!/bin/bash

# Runs the tests registered with CTest in the build directory "build": all of
# them by default, or only the C++ API or the Python API tests (see --help).
# Every test must pass before a pull request is opened or merged.

set -euo pipefail

show_usage() {
    echo "Usage: $0 [option]"
    echo
    echo "Options:"
    echo "  -a, --all     Run all tests"
    echo "  -c, --cpp     Run only the C++ API tests"
    echo "  -p, --python  Run only the Python API tests"
    echo "  -h, --help    Show this help message"
    echo
    echo "With no option, all tests are run."
}

BUILD_DIR="build"

if [ "$#" -eq 0 ]; then
    ctest --test-dir "${BUILD_DIR}" --output-on-failure
    exit 0
fi

if [ "$#" -gt 1 ]; then
    echo "Error: Expected at most one option."
    echo
    show_usage
    exit 1
fi

case "$1" in
    -a|--all)
        ctest --test-dir "${BUILD_DIR}" --output-on-failure
        ;;
    -c|--cpp)
        ctest --test-dir "${BUILD_DIR}" -L cpp_api --output-on-failure
        ;;
    -p|--python)
        ctest --test-dir "${BUILD_DIR}" -L python_api --output-on-failure
        ;;
    -h|--help)
        show_usage
        ;;
    *)
        echo "Error: Unknown option '$1'."
        echo
        show_usage
        exit 1
        ;;
esac
