"""
Constants of the generated road. The later stages get these values from <scene>_map.json, never from here.
"""

W = 3.5                 # lane width
SHOULDER_M = 3.0
SPLIT_GAP_M = 4.0          # half length of the junction where a branch leaves
DIVERGE_LEN_M = 100.0      # a branch moves this far along the road while it pulls away sideways
DIVERGE_D_M = 10.0         # ... by this much (the strip between the ego road and the branch)
RISE_LEN_M = 100.0         # a branch reaches its full height this far after it starts to climb (6 m: ~6 % average)
RISE_START_M = 55.0        # ... which it does only once it has pulled away (about 5.7 m apart), so the
