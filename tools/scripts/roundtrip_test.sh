#!/bin/bash
# Copyright (c) the JPEG XL Project Authors. All rights reserved.
#
# Use of this source code is governed by a BSD-style
# license that can be found in the LICENSE file.

# End-to-end roundtrip tests for cjxl and djxl tools.

SELF=$(realpath "$0")
MYDIR=$(dirname "${SELF}")
JPEGXL_TEST_DATA_PATH="${MYDIR}/../../testdata"

set -eux

# Temporary files cleanup hooks.
CLEANUP_FILES=()
cleanup() {
  if [[ ${#CLEANUP_FILES[@]} -ne 0 ]]; then
    rm -rf "${CLEANUP_FILES[@]}"
  fi
}
trap 'retcode=$?; { set +x; } 2>/dev/null; cleanup' INT TERM EXIT

roundtrip_lossless_pnm_test() {
  local infn="${JPEGXL_TEST_DATA_PATH}/$1"
  local jxlfn="$(mktemp -p "$tmpdir")"
  local outfn="$(mktemp -p "$tmpdir").${infn: -3}"

  "${encoder}" "${infn}" "${jxlfn}" -d 0 -e 1
  "${decoder}" "${jxlfn}" "${outfn}"
  diff "${infn}" "${outfn}"
}

roundtrip_test() {
  local infn="${JPEGXL_TEST_DATA_PATH}/$1"
  local encargs="$2"
  local maxdist="$3"
  local jxlfn="$(mktemp -p "$tmpdir")"

  "${encoder}" "${infn}" "${jxlfn}" $encargs

  if [ "${infn: -3}" == "jpg" ]; then
      local outfn="$(mktemp -p "$tmpdir").jpg"

      # Test losless jpeg reconstruction.
      "${decoder}" "${jxlfn}" "${outfn}" --num_reps 2
      diff "${infn}" "${outfn}"

      # Test decoding to pixels.
      "${decoder}" "${jxlfn}" "${outfn}" --num_reps 2 --pixels_to_jpeg
      local dist="$("${comparator}" "${infn}" "${outfn}")"
      python3 -c "import sys; sys.exit(not ${dist} > 0.0)"
      python3 -c "import sys; sys.exit(not ${dist} < 0.005)"
      
      # Test decoding to pixels by setting the --jpeg_quality flag.
      "${decoder}" "${jxlfn}" "${outfn}" --num_reps 2 --jpeg_quality 100
      local dist="$("${comparator}" "${infn}" "${outfn}")"
      python3 -c "import sys; sys.exit(not ${dist} > 0.0)"
      python3 -c "import sys; sys.exit(not ${dist} < 0.005)"

      # Test decoding to pixels by writing to a png.
      outfn="$(mktemp -p "$tmpdir").png"
      "${decoder}" "${jxlfn}" "${outfn}" --num_reps 2
      local dist="$("${comparator}" "${infn}" "${outfn}")"
      python3 -c "import sys; sys.exit(not ${dist} > 0.0)"
      python3 -c "import sys; sys.exit(not ${dist} < 0.005)"
  else
      # Test decoding to png.
      local outfn="$(mktemp -p "$tmpdir").png"
      "${decoder}" "${jxlfn}" "${outfn}" --num_reps 2
      local dist="$("${comparator}" "${infn}" "${outfn}")"
      python3 -c "import sys; sys.exit(not ${dist} <= ${maxdist})"

      # Test decoding to 16 bit png.
      "${decoder}" "${jxlfn}" "${outfn}" --bits_per_sample 16
      local dist="$("${comparator}" "${infn}" "${outfn}")"
      python3 -c "import sys; sys.exit(not ${dist} <= ${maxdist} + 0.0002)"

      # Test decoding to pfm.
      local outfn="$(mktemp -p "$tmpdir").pfm"
      "${decoder}" "${jxlfn}" "${outfn}"
      local dist="$("${comparator}" "${infn}" "${outfn}")"
      python3 -c "import sys; sys.exit(not ${dist} <= ${maxdist} + 0.0005)"

      # Test decoding to ppm.
      local outfn="$(mktemp -p "$tmpdir").ppm"
      "${decoder}" "${jxlfn}" "${outfn}"
      local dist="$("${comparator}" "${infn}" "${outfn}")"
      python3 -c "import sys; sys.exit(not ${dist} <= ${maxdist})"

      # Test decoding to 16 bit ppm.
      "${decoder}" "${jxlfn}" "${outfn}" --bits_per_sample 16
      local dist="$("${comparator}" "${infn}" "${outfn}")"
      python3 -c "import sys; sys.exit(not ${dist} <= ${maxdist} + 0.0005)"

      # Test decoding to jpg.
      outfn="$(mktemp -p "$tmpdir").jpg"
      "${decoder}" "${jxlfn}" "${outfn}" --num_reps 2
      local dist="$("${comparator}" "${infn}" "${outfn}")"
      python3 -c "import sys; sys.exit(not ${dist} <= ${maxdist} + 0.05)"
  fi
}

check_modular_error() {
  local input="$1" output="$2" expected="$3" status=0
  shift 3
  "${encoder}" "${input}" "${output}" "$@" 2>"${tmpdir}/error" || status=$?
  test "${status}" -eq 1
  grep -F -- "${expected}" "${tmpdir}/error"
  if [[ "${expected}" == "${ma}" ]]; then
    grep -F -- "--iterations=0" "${tmpdir}/error"
    if grep -F -e "JxlEncoderProcessOutput failed." \
        -e "JxlEncoderAddChunkedFrame() failed." \
        -e "EncodeImageJXL() failed." "${tmpdir}/error"; then
      return 1
    fi
  elif grep -F "MA tree learning" "${tmpdir}/error"; then
    return 1
  fi
}

main() {
  local tmpdir=$(mktemp -d)
  CLEANUP_FILES+=("${tmpdir}")

  local build_dir="${1:-}"
  if [[ -z "${build_dir}" ]]; then
    build_dir=$(realpath "${MYDIR}/../../build")
  fi

  local encoder="${build_dir}/tools/cjxl"
  local decoder="${build_dir}/tools/djxl"
  local comparator="${build_dir}/tools/ssimulacra_main"

  roundtrip_test "jxl/flower/flower_small.rgb.png" "-e 1" 0.02
  roundtrip_test "jxl/flower/flower_small.rgb.png" "-e 1 -d 0.0" 0.0
  roundtrip_test "jxl/flower/flower_small.rgb.depth8.ppm" \
		 "-e 1 --streaming_input" 0.02
  roundtrip_test "jxl/flower/flower_small.rgb.depth8.ppm" \
		 "-e 1 -d 0.0 --streaming_input" 0.0
  roundtrip_test "jxl/flower/flower_small.rgb.depth8.ppm" \
		 "-e 1 --streaming_output" 0.02
  roundtrip_test "jxl/flower/flower_small.rgb.depth8.ppm" \
		 "-e 1 -d 0.0 --streaming_input --streaming_output" 0.0
  roundtrip_test "jxl/flower/flower_cropped.jpg" "-e 1" 0.0

  roundtrip_test "jxl/flower/flower.png" "-e 6" 0.02

  roundtrip_lossless_pnm_test "jxl/flower/flower_small.rgb.depth1.ppm"
  roundtrip_lossless_pnm_test "jxl/flower/flower_small.g.depth1.pgm"
  for i in `seq 2 16`; do
      roundtrip_lossless_pnm_test "jxl/flower/flower_small.rgb.depth$i.ppm"
      roundtrip_lossless_pnm_test "jxl/flower/flower_small.g.depth$i.pgm"
      roundtrip_lossless_pnm_test "jxl/flower/flower_small.ga.depth$i.pam"
      roundtrip_lossless_pnm_test "jxl/flower/flower_small.rgba.depth$i.pam"
  done

  local png="${JPEGXL_TEST_DATA_PATH}/jxl/flower/flower_small.rgba.png"
  local out="${tmpdir}/output.jxl"
  local ma="Lossy modular encoding requires MA tree learning"
  check_modular_error "${png}" "${out}" "${ma}" -m 1 -I 0
  test ! -e "${out}"
  "${encoder}" "${png}" "${out}" -m 1 -I 0 --num_reps=0 --quiet
  test ! -e "${out}"
  printf 'keep' >"${out}"
  local flags=(--streaming_output --modular=1 --iterations=0)
  check_modular_error "${png}" "${out}" "${ma}" "${flags[@]}" -q 90
  check_modular_error "${png}" "${out}" "Setting frame distance failed" \
    "${flags[@]}" -d 26 --codestream_level=6 -a 26
  check_modular_error "${png}" "${out}" "Setting --codestream_level failed" \
    "${flags[@]}" --codestream_level=6 -a 26
  check_modular_error "${png}" "${out}" "Setting alpha distance failed" "${flags[@]}" -a 26
  check_modular_error "${png}" "${out}" "premultiply must be" "${flags[@]}" --premultiply=2
  "${encoder}" --help >"${tmpdir}/help" 2>&1
  if grep -Eq 'the input can be .*, GIF(,|$)' "${tmpdir}/help"; then
    # Frame indexing delays validation of the output mode until a later frame.
    local gif="${JPEGXL_TEST_DATA_PATH}/jxl/traffic_light.gif"
    local distance
    for distance in 1 0; do
      check_modular_error "${gif}" "${out}" "Setting option id 40 failed." \
        "${flags[@]}" -d "${distance}" --frame_indexing=11 --output_mode=3
    done
  fi
  "${encoder}" "${png}" "${out}" "${flags[@]}" --num_reps=0 --quiet
  printf 'keep' | cmp - "${out}"
  "${encoder}" "${png}" --disable_output -I 0
  "${encoder}" "${png}" --disable_output -m 1 -I 1
  "${encoder}" "${png}" "${out}" "${flags[@]}" -d 0
  "${encoder}" "${png}" "${tmpdir}/repeat.jxl" "${flags[@]}" -d 0 --num_reps=2
  test -s "${out}"
  cmp "${out}" "${tmpdir}/repeat.jxl"
  "${encoder}" "${png}" --disable_output -m 1 -I 0 -q 100
  "${encoder}" "${JPEGXL_TEST_DATA_PATH}/jxl/flower/flower_cropped.jpg" \
    --disable_output -m 1 -I 0
}

main "$@"
