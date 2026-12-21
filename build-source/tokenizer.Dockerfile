FROM python:3.10-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
WORKDIR /app
ARG PIP_INDEX_URL=https://pypi.org/simple
COPY build-source/requirements.txt /tmp/upstream.txt
RUN grep -E '^(dm-haiku|hydra-core|jax|jaxlib|jax-dataclasses|ml-collections|optax|pandas|scipy)==' /tmp/upstream.txt > /tmp/core.txt && \
    pip install --no-cache-dir -r /tmp/core.txt 'setuptools<69' numpy==1.24.4 biopython==1.80 biopandas==0.4.1 \
      dm-tree==0.1.8 chex==0.1.85 ml-dtypes==0.3.2 'cloudpathlib==0.11.*' tqdm six && pip check
COPY structure_tokenizer structure_tokenizer
COPY scripts scripts
COPY config config
COPY casp14_pdbs casp14_pdbs
RUN python -c 'from scripts.inference_runner import InferenceRunner; import optax'
COPY ckpt/4k_df_1/params.npz ckpt/4k_df_1/state_variables.npy weights/4k_df_1/
RUN cd weights/4k_df_1 && printf '%s\n' \
    '0207ef136142ec2899e33609b576b17f4f03665470d34aa69e43fe18c13fcc77  params.npz' \
    'd85f21450f30b58ef8d8280b403df832acb955522f7145ff69f424fce5abba59  state_variables.npy' | sha256sum -c -
CMD ["python", "-c", "import jax; from scripts.inference_runner import InferenceRunner; p=InferenceRunner.load_params('weights/4k_df_1',jax.devices()); print(jax.devices(),sum(x.size for x in jax.tree_util.tree_leaves(p)))"]
