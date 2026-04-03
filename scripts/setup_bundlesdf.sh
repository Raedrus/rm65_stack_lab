#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="${ROOT_DIR}/third_party/BundleSDF"
CONDA_ENV_NAME="${BUNDLE_SDF_CONDA_ENV:-lab}"
WEIGHT_PATH="${REPO_DIR}/BundleTrack/LoFTR/weights/outdoor_ds.ckpt"

if [[ ! -d "${REPO_DIR}" ]]; then
  echo "[BundleSDF] Cloning repo into ${REPO_DIR}"
  git clone --depth 1 https://github.com/NVlabs/BundleSDF.git "${REPO_DIR}"
fi

mkdir -p "$(dirname "${WEIGHT_PATH}")"

if [[ ! -f "${WEIGHT_PATH}" ]]; then
  cat <<EOF
[BundleSDF] Missing required LoFTR weights:
  ${WEIGHT_PATH}

Download 'outdoor_ds.ckpt' from the official BundleSDF instructions and place it there.
The current rm65 integration does not require XMem weights because it supplies masks from task/robot priors.
EOF
  exit 1
fi

if [[ -z "${CONDA_PREFIX:-}" && -f "/home/rae/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source /home/rae/miniconda3/etc/profile.d/conda.sh
  conda activate "${CONDA_ENV_NAME}"
fi

echo "[BundleSDF] Building in conda env '${CONDA_ENV_NAME}'"
cd "${REPO_DIR}"

TORCH_INFO="$(python - <<'PY'
import os
import torch
torch_dir = os.path.dirname(torch.__file__)
torch_lib_dir = os.path.join(torch_dir, "lib")
torch_parent_dir = os.path.dirname(torch_dir)
major, minor = torch.cuda.get_device_capability(0)
print(torch_parent_dir)
print(torch_lib_dir)
print(f"{major}.{minor}")
print(torch.__version__)
PY
)"

TORCH_PY_PARENT_DIR="$(echo "${TORCH_INFO}" | sed -n '1p')"
TORCH_LIB_DIR="$(echo "${TORCH_INFO}" | sed -n '2p')"
TORCH_ARCH="$(echo "${TORCH_INFO}" | sed -n '3p')"
TORCH_VERSION="$(echo "${TORCH_INFO}" | sed -n '4p')"

NVIDIA_CUDA_PATHS="$(python - <<'PY'
from importlib import import_module
from pathlib import Path

include_dirs = []
library_dirs = []
for module_name in [
    "nvidia.cuda_runtime",
    "nvidia.cusparse",
    "nvidia.cublas",
    "nvidia.cusolver",
    "nvidia.curand",
    "nvidia.cufft",
    "nvidia.cuda_nvrtc",
    "nvidia.nvjitlink",
]:
    try:
        module = import_module(module_name)
    except ImportError:
        continue
    root = Path(module.__file__).resolve().parent
    include_dir = root / "include"
    lib_dir = root / "lib"
    if include_dir.is_dir():
        include_dirs.append(str(include_dir))
    if lib_dir.is_dir():
        library_dirs.append(str(lib_dir))
print(";".join(include_dirs))
print(";".join(library_dirs))
PY
)"

EXTRA_CUDA_INCLUDE_DIRS="$(echo "${NVIDIA_CUDA_PATHS}" | sed -n '1p')"
EXTRA_CUDA_LIBRARY_DIRS="$(echo "${NVIDIA_CUDA_PATHS}" | sed -n '2p')"

CUDA_TOOLKIT_ROOT=""
for candidate in "${CONDA_PREFIX:-}" "${CUDA_HOME:-}" /usr/local/cuda /usr/local/cuda-13.1 /usr/local/cuda-13; do
  if [[ -n "${candidate}" && -x "${candidate}/bin/nvcc" && -f "${candidate}/targets/x86_64-linux/include/cuda.h" ]]; then
    CUDA_TOOLKIT_ROOT="${candidate}"
    break
  fi
done

if [[ -z "${CUDA_TOOLKIT_ROOT}" ]]; then
  echo "[BundleSDF] Could not find a CUDA toolkit root containing nvcc and cuda.h"
  exit 1
fi

export LD_LIBRARY_PATH="${TORCH_LIB_DIR}:${LD_LIBRARY_PATH:-}"
export TORCH_LIBRARIES="${TORCH_LIB_DIR}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-${TORCH_ARCH}}"
export FORCE_CUDA=1
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/tmp/torch_extensions}"
export CUDA_HOME="${CUDA_TOOLKIT_ROOT}"
export CUDAToolkit_ROOT="${CUDA_TOOLKIT_ROOT}"
export PATH="${CUDA_TOOLKIT_ROOT}/bin:${PATH}"
export CPLUS_INCLUDE_PATH="${CUDA_TOOLKIT_ROOT}/targets/x86_64-linux/include:${CPLUS_INCLUDE_PATH:-}"
export C_INCLUDE_PATH="${CUDA_TOOLKIT_ROOT}/targets/x86_64-linux/include:${C_INCLUDE_PATH:-}"
export LIBRARY_PATH="${CUDA_TOOLKIT_ROOT}/targets/x86_64-linux/lib:${CUDA_TOOLKIT_ROOT}/targets/x86_64-linux/lib/stubs:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="${CUDA_TOOLKIT_ROOT}/targets/x86_64-linux/lib:${CUDA_TOOLKIT_ROOT}/targets/x86_64-linux/lib/stubs:${LD_LIBRARY_PATH}"
if [[ -n "${EXTRA_CUDA_INCLUDE_DIRS}" ]]; then
  export CPLUS_INCLUDE_PATH="${EXTRA_CUDA_INCLUDE_DIRS//;/:}:${CPLUS_INCLUDE_PATH}"
  export C_INCLUDE_PATH="${EXTRA_CUDA_INCLUDE_DIRS//;/:}:${C_INCLUDE_PATH}"
fi
if [[ -n "${EXTRA_CUDA_LIBRARY_DIRS}" ]]; then
  export LIBRARY_PATH="${EXTRA_CUDA_LIBRARY_DIRS//;/:}:${LIBRARY_PATH}"
  export LD_LIBRARY_PATH="${EXTRA_CUDA_LIBRARY_DIRS//;/:}:${LD_LIBRARY_PATH}"
fi
export CMAKE_LIBRARY_PATH="/home/rae/miniconda3/lib:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:${CMAKE_LIBRARY_PATH:-}"

if [[ -n "${CONDA_PREFIX:-}" ]]; then
  mkdir -p "${CONDA_PREFIX}/include"
  if [[ -f "/usr/include/zmq.h" && ! -e "${CONDA_PREFIX}/include/zmq.h" ]]; then
    ln -s /usr/include/zmq.h "${CONDA_PREFIX}/include/zmq.h"
  fi
  if [[ -f "/usr/include/zmq.hpp" && ! -e "${CONDA_PREFIX}/include/zmq.hpp" ]]; then
    ln -s /usr/include/zmq.hpp "${CONDA_PREFIX}/include/zmq.hpp"
  fi
  if [[ -f "/usr/include/zmq_addon.hpp" && ! -e "${CONDA_PREFIX}/include/zmq_addon.hpp" ]]; then
    ln -s /usr/include/zmq_addon.hpp "${CONDA_PREFIX}/include/zmq_addon.hpp"
  fi
  if [[ -d "/usr/include/flann" && ! -e "${CONDA_PREFIX}/include/flann" ]]; then
    ln -s /usr/include/flann "${CONDA_PREFIX}/include/flann"
  fi
  if [[ -n "${EXTRA_CUDA_INCLUDE_DIRS:-}" ]]; then
    IFS=';' read -r -a extra_cuda_include_array <<< "${EXTRA_CUDA_INCLUDE_DIRS}"
    for include_dir in "${extra_cuda_include_array[@]}"; do
      [[ -d "${include_dir}" ]] || continue
      while IFS= read -r -d '' header_path; do
        header_name="$(basename "${header_path}")"
        target_path="${CONDA_PREFIX}/include/${header_name}"
        if [[ ! -e "${target_path}" ]]; then
          ln -s "${header_path}" "${target_path}"
        fi
      done < <(find "${include_dir}" -maxdepth 1 -type f \( -name '*.h' -o -name '*.hpp' \) -print0)
    done
  fi
fi
if [[ -d "/usr/lib/x86_64-linux-gnu/cmake/pcl" ]]; then
  export PCL_DIR="/usr/lib/x86_64-linux-gnu/cmake/pcl"
  export CMAKE_PREFIX_PATH="/usr/lib/x86_64-linux-gnu/cmake/pcl:${CMAKE_PREFIX_PATH:-}"
fi
if [[ -f "/usr/lib/x86_64-linux-gnu/cmake/opencv4/OpenCVConfig.cmake" ]]; then
  export OpenCV_DIR="/usr/lib/x86_64-linux-gnu/cmake/opencv4"
  export CMAKE_PREFIX_PATH="${OpenCV_DIR}:${CMAKE_PREFIX_PATH:-}"
fi
if [[ -f "/home/rae/miniconda3/lib/cmake/yaml-cpp/yaml-cpp-config.cmake" ]]; then
  YAML_CPP_DIR="/home/rae/miniconda3/lib/cmake/yaml-cpp"
  export CMAKE_PREFIX_PATH="${YAML_CPP_DIR}:${CMAKE_PREFIX_PATH:-}"
elif [[ -f "/usr/lib/x86_64-linux-gnu/cmake/yaml-cpp/yaml-cpp-config.cmake" ]]; then
  YAML_CPP_DIR="/usr/lib/x86_64-linux-gnu/cmake/yaml-cpp"
  export CMAKE_PREFIX_PATH="${YAML_CPP_DIR}:${CMAKE_PREFIX_PATH:-}"
fi
if [[ -f "${CONDA_PREFIX:-}/lib/python3.11/site-packages/pybind11/share/cmake/pybind11/pybind11Config.cmake" ]]; then
  export pybind11_DIR="${CONDA_PREFIX}/lib/python3.11/site-packages/pybind11/share/cmake/pybind11"
  export CMAKE_PREFIX_PATH="${pybind11_DIR}:${CMAKE_PREFIX_PATH:-}"
elif [[ -f "/usr/lib/cmake/pybind11/pybind11Config.cmake" ]]; then
  export pybind11_DIR="/usr/lib/cmake/pybind11"
  export CMAKE_PREFIX_PATH="${pybind11_DIR}:${CMAKE_PREFIX_PATH:-}"
fi
if [[ -f "/lib/x86_64-linux-gnu/libblas.so" ]]; then
  BLAS_LIB_PATH="/lib/x86_64-linux-gnu/libblas.so"
elif [[ -f "/usr/lib/x86_64-linux-gnu/libblas.so" ]]; then
  BLAS_LIB_PATH="/usr/lib/x86_64-linux-gnu/libblas.so"
fi
if [[ -f "/lib/x86_64-linux-gnu/liblapack.so" ]]; then
  LAPACK_LIB_PATH="/lib/x86_64-linux-gnu/liblapack.so"
elif [[ -f "/usr/lib/x86_64-linux-gnu/liblapack.so" ]]; then
  LAPACK_LIB_PATH="/usr/lib/x86_64-linux-gnu/liblapack.so"
fi
if [[ -f "/lib/x86_64-linux-gnu/libzmq.so" ]]; then
  ZMQ_LIB_PATH="/lib/x86_64-linux-gnu/libzmq.so"
elif [[ -f "/usr/lib/x86_64-linux-gnu/libzmq.so" ]]; then
  ZMQ_LIB_PATH="/usr/lib/x86_64-linux-gnu/libzmq.so"
fi

echo "[BundleSDF] Using torch ${TORCH_VERSION}"
echo "[BundleSDF] TORCH_PY_PARENT_DIR=${TORCH_PY_PARENT_DIR}"
echo "[BundleSDF] TORCH_LIB_DIR=${TORCH_LIB_DIR}"
echo "[BundleSDF] CUDA_HOME=${CUDA_HOME}"
if [[ -n "${PCL_DIR:-}" ]]; then
  echo "[BundleSDF] PCL_DIR=${PCL_DIR}"
fi
if [[ -n "${OpenCV_DIR:-}" ]]; then
  echo "[BundleSDF] OpenCV_DIR=${OpenCV_DIR}"
fi
if [[ -n "${YAML_CPP_DIR:-}" ]]; then
  echo "[BundleSDF] yaml-cpp_DIR=${YAML_CPP_DIR}"
fi
if [[ -n "${pybind11_DIR:-}" ]]; then
  echo "[BundleSDF] pybind11_DIR=${pybind11_DIR}"
fi
if [[ -n "${BLAS_LIB_PATH:-}" ]]; then
  echo "[BundleSDF] BLAS_LIB_PATH=${BLAS_LIB_PATH}"
fi
if [[ -n "${LAPACK_LIB_PATH:-}" ]]; then
  echo "[BundleSDF] LAPACK_LIB_PATH=${LAPACK_LIB_PATH}"
fi
if [[ -n "${ZMQ_LIB_PATH:-}" ]]; then
  echo "[BundleSDF] ZMQ_LIB_PATH=${ZMQ_LIB_PATH}"
fi
if [[ -n "${EXTRA_CUDA_INCLUDE_DIRS:-}" ]]; then
  echo "[BundleSDF] EXTRA_CUDA_INCLUDE_DIRS=${EXTRA_CUDA_INCLUDE_DIRS}"
fi
if [[ -n "${EXTRA_CUDA_LIBRARY_DIRS:-}" ]]; then
  echo "[BundleSDF] EXTRA_CUDA_LIBRARY_DIRS=${EXTRA_CUDA_LIBRARY_DIRS}"
fi
echo "[BundleSDF] TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}"

cd "${REPO_DIR}/mycuda"
rm -rf build *egg*
python -m pip install -e . --no-build-isolation
python -m pip install pyzmq

cd "${REPO_DIR}/BundleTrack"
rm -rf build
mkdir build
cd build
cmake \
  -DPCL_DIR="${PCL_DIR:-}" \
  -DOpenCV_DIR="${OpenCV_DIR:-}" \
  -Dyaml-cpp_DIR="${YAML_CPP_DIR:-}" \
  -Dpybind11_DIR="${pybind11_DIR:-}" \
  -DBLAS_LIBRARIES="${BLAS_LIB_PATH:-}" \
  -DLAPACK_LIBRARIES="${LAPACK_LIB_PATH:-}" \
  -DZMQ_LIB="${ZMQ_LIB_PATH:-}" \
  -DEXTRA_CUDA_INCLUDE_DIRS="${EXTRA_CUDA_INCLUDE_DIRS:-}" \
  -DEXTRA_CUDA_LIBRARY_DIRS="${EXTRA_CUDA_LIBRARY_DIRS:-}" \
  ..
make -j"$(nproc)"

cat <<EOF
[BundleSDF] Build complete.

Try collection with:
  python scripts/collect_diffusion_demos.py --perception-backend bundlesdf

Try inference with:
  python scripts/run_mdf_inference.py --perception-backend bundlesdf --control-mode policy_only
EOF
