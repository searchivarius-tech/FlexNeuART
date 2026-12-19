#!/bin/bash -e
set -o pipefail
echo "Installing extra binaries into the current directory!"
withGiza="$1"
[ ! -z "$withGiza" ]  || { echo "Specify the MGIZA installation flag (1st arg)" ; exit 1 ; }

# Apple Silicon: use the macOS 26.5 SDK if installed to avoid linker
# failures with the newer SDK when building the native trec_eval binary.
if [[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 && -z "${SDKROOT:-}" ]]; then
    sdk=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
    if [[ -d "$sdk" ]]; then
        export SDKROOT="$sdk"
    fi
fi

cd "$dstDir"
curr_dir=$PWD

python -m spacy download en_core_web_sm

TREC_EVAL_VER="9.0.7"
trec_file_pref=v${TREC_EVAL_VER}
rm -f "${trec_file_pref}.tar.gz"
wget https://github.com/usnistgov/trec_eval/archive/refs/tags/${trec_file_pref}.tar.gz
tar zxvf ${trec_file_pref}.tar.gz
rm -f trec_eval
ln -s trec_eval-${TREC_EVAL_VER} trec_eval
rm "${trec_file_pref}.tar.gz"

cd $curr_dir/trec_eval
cmake_args=(-DCMAKE_POLICY_VERSION_MINIMUM=3.5)
if [[ "$(uname -s)" == Darwin && -n "${SDKROOT:-}" ]]; then
  echo "Building with macOS SDK: $SDKROOT"
  # trec_eval's Makefile defines CC and CFLAGS itself, so pass the SDK to
  # the compiler explicitly. clang also forwards -isysroot to the linker.
  make "CC=${CC:-gcc} -isysroot \"$SDKROOT\""
  cmake_args+=("-DCMAKE_OSX_SYSROOT=$SDKROOT")
else
  make
fi

if [ "$withGiza" = "1" ] ; then
  if command -v uv >/dev/null 2>&1 ; then
    uv pip install --python "$(command -v python)" cmake
  else
    python -m pip install cmake
  fi

  cd $curr_dir
  rm -rf mgiza
  git clone https://github.com/moses-smt/mgiza.git
  cd mgiza/mgizapp
  # MGIZA declares CMake policies older than the minimum supported by CMake 4.
  cmake "${cmake_args[@]}" .
  make -j 4
  make install
fi

echo "Extra binaries are installed!"
