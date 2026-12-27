# Revo2 model provenance

Hand links, meshes, mounting transforms, inertias, joint limits and mimic ratios:
https://github.com/unitreerobotics/unitree_ros/blob/5994d4faef0a9cadd3287f8de0199a67eeb2a259/robots/g1_with_brainco_hand/g1_29dof_mode_15_brainco_hand.urdf

`source.urdf` retains the upstream hand subtrees and bare wrist links. Meshes were
copied from the local robot_policy_deploy mirror of this upstream asset, without
changes; all 36 mesh SHA256 values were also checked against the pinned upstream
files on 2026-10-12. `manifest.json` records them. The upstream BSD license is included.
`revo2.xml` is independently converted from that URDF, not the RPD assembled model.
Equal-limit tip joints become fixed transforms at their stated angle (including
the left four fingertip marker joints with lower=upper=1). The ten mimic joints
become MuJoCo equalities. Only the twelve active joints have position servos.
Contact meshes use convex approximations; hand-to-hand/self contact is disabled,
while contacts with ordinary body/environment geoms are enabled.

Servo kp=3, kv=0.08, armature=0.001, damping=0.02 are simulation choices, not measured
hardware identification. Effort limits come from the URDF. This model does not
establish real grasp/contact fidelity or hardware equivalence.

`wrists.json` contains the bare wrist inertias from the same URDF, replacing native
G1 rubber-hand composite inertia in the complete execution asset. The policy's native FK model
and 29-joint body contract are unchanged.

`g1_revo2.xml` is the complete default G1 execution asset. Body XML and unmodified
`body_meshes/` originate from `elijahgalahad/g1_xmls`, snapshot
`1c1d082f299126b9272e81c04121ff347c97fa8f`, file `g1-mode_13_15.xml`:
https://huggingface.co/elijahgalahad/g1_xmls/tree/1c1d082f299126b9272e81c04121ff347c97fa8f
The static model substitutes the bare wrist inertias, removes rubber-hand geoms,
and embeds the hand subtrees, mesh declarations, servos and equalities from
`revo2.xml`. Body mesh SHA256 values are also recorded in `manifest.json`.
The standalone `revo2.xml` is the reduced asset for hand retarget FK/Jacobians
and offline servo tests; it preserves the same hand kinematics and couplings.
`source.urdf` and `wrists.json` are source-checkout evidence/test assets; runtime
wheels include both the complete model and reduced hand model, meshes and
provenance metadata/license.
No runtime assembly or model-selection flag is required.

The `head_rgb` camera uses robot_policy_deploy's G1 camera contract: parent
`torso_link`, position `0.08 0 0.34`, xyaxes `0 -1 0 0.5 0 0.8660254`, vertical
field of view 75 degrees. This matches the mount parameters, not the complete
scene geometry, lighting or rendered pixels of that simulator.
