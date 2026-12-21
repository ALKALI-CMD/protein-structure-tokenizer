import jax
import jax.numpy as jnp
from scripts.inference_runner import InferenceRunner

assert jax.default_backend() == "gpu"
x = jnp.ones((128, 128))
grad = jax.jit(jax.grad(lambda w: jnp.sum(w @ x)))(x)
assert float(grad[0, 0]) == 128
print(jax.devices(), grad.device, "gradient OK")
