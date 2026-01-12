# Change current directory into project root
original_dir=$(pwd)
script_dir=$(dirname "$0")
cd "$script_dir"

# Remove old dist file, build, and install
rm -rf dist
rm -rf build
# enable timeout polling
ENABLE_FAST_DEBUG=0 ENABLE_TIMEOUT_CHECK=0 NVSHMEM_DIR=/usr/local/mtshmem python setup.py bdist_wheel
pip install --force-reinstall dist/*.whl

# Open users' original directory
cd "$original_dir"
