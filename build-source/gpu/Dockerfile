FROM pst:4k-cpu
RUN pip install --no-cache-dir --no-deps scipy==1.13.1 jax==0.4.35 jaxlib==0.4.35 jax-cuda12-plugin==0.4.35 jax-cuda12-pjrt==0.4.35 ml-dtypes==0.4.1 dm-haiku==0.0.13 && pip check
ENV JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
ENV PATH=/usr/local/cuda/bin:$PATH LD_LIBRARY_PATH=/usr/local/cuda/lib64:/opt/nvidia:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
