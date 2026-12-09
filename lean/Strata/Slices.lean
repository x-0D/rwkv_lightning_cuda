/-
Strata-MoE: graft geometry and budget ledger, proved in Lean 4 core.

This file is the machine-checked counterpart of `tools/strata_spec.py` and
`docs/strata-moe.md`. It proves:

* the depth-band geometry (`bandBound l = l * 61 / 24`, 24 bands covering the
  donor's 61 layers, the host inverse landing inside its band);
* the f-axis group partition (16 groups of 1024 units tile 16384);
* the graft slice sizes (a grafted expert stores two truncated tensors of
  `group * d_bb` each, zero extra parameters);
* every budget number of the ledger: backbone, donor, expert slices, gates,
  active per token, pack total.

Tensor names and shapes mirror `cuda/modeling_rwkv7/weights/load.cu`
(`for_each_layer_source_tensor`); the low-rank width is `d / 16`.
-/

namespace Strata

/-! ### Model geometry -/

/-- Backbone channels (`rwkv7-g1m-1.5b`). -/
def dBB : Nat := 2048
/-- Donor channels (`rwkv7-g1m-13.3b`). -/
def dEx : Nat := 4096
/-- Backbone layers (the band count). -/
def bandCount : Nat := 24
/-- Donor layers. -/
def lEx : Nat := 61
/-- Donor FFN width (the contraction axis). -/
def fEx : Nat := 16384
/-- Backbone FFN width. -/
def fBB : Nat := 8192
/-- World tokenizer rows. -/
def vocab : Nat := 65536
/-- Default expert count (`--experts`). -/
def experts : Nat := 16
/-- g1m low-rank width convention: `d / 16`. -/
def rankOf (d : Nat) : Nat := d / 16

theorem lEx_value : lEx = 61 := rfl
theorem bandCount_value : bandCount = 24 := rfl
theorem dBB_value : dBB = 2048 := rfl
theorem fEx_value : fEx = 16384 := rfl
theorem experts_value : experts = 16 := rfl

/-! ### Depth bands

Donor layer `ell` is hosted by backbone layer `bandHost ell`; band `l` spans
`[bandBound l, bandBound (l+1))` with `bandBound l = l * 61 / 24`. -/

def bandBound (l : Nat) : Nat := l * lEx / bandCount
def bandHost (ell : Nat) : Nat := (ell * bandCount + (bandCount - 1)) / lEx

theorem bandBound_zero : bandBound 0 = 0 := by
  show 0 * 61 / 24 = 0
  rfl

theorem bandBound_last : bandBound bandCount = lEx := by
  show 24 * 61 / 24 = 61
  rfl

theorem bandBound_mono (l : Nat) : bandBound l ≤ bandBound (l + 1) := by
  show l * 61 / 24 ≤ (l + 1) * 61 / 24
  omega

theorem bandBound_lt_last (l : Nat) (hl : l < bandCount) : bandBound l < lEx := by
  rw [bandCount_value] at hl
  show l * 61 / 24 < 61
  omega

/-- Every donor layer is hosted by a backbone layer inside the band count. -/
theorem bandHost_lt (ell : Nat) (h : ell < lEx) : bandHost ell < bandCount := by
  rw [lEx_value] at h
  show (ell * 24 + 23) / 61 < 24
  omega

/-- The host inverse is sound: donor layer `ell` lies in its own band. -/
theorem bandHost_in_band (ell : Nat) (h : ell < lEx) :
    bandBound (bandHost ell) ≤ ell ∧ ell < bandBound (bandHost ell + 1) := by
  rw [lEx_value] at h
  have hq : 61 * ((ell * 24 + 23) / 61) + (ell * 24 + 23) % 61 = ell * 24 + 23 :=
    Nat.div_add_mod _ _
  have hr : (ell * 24 + 23) % 61 < 61 := Nat.mod_lt _ (by decide)
  show ((ell * 24 + 23) / 61) * 61 / 24 ≤ ell ∧ ell < ((ell * 24 + 23) / 61 + 1) * 61 / 24
  constructor
  · omega
  · omega

/-- Bands cover `[0, 61)`: every donor layer belongs to some backbone band. -/
theorem bands_cover (ell : Nat) (h : ell < lEx) :
    ∃ l, l < bandCount ∧ bandBound l ≤ ell ∧ ell < bandBound (l + 1) := by
  refine ⟨bandHost ell, bandHost_lt ell h, ?_, ?_⟩
  · exact (bandHost_in_band ell h).1
  · exact (bandHost_in_band ell h).2

/-- Hosts are monotone, so bands are disjoint and ordered. -/
theorem bandHost_mono (a b : Nat) (h : a ≤ b) : bandHost a ≤ bandHost b := by
  show (a * 24 + 23) / 61 ≤ (b * 24 + 23) / 61
  omega

/-! ### f-axis groups

The deterministic partition: `experts` groups of `groupSize` units each;
`groupBound g = g * groupSize` with `groupBound experts = 16384`. -/

def groupSize : Nat := fEx / experts
def groupBound (g : Nat) : Nat := g * groupSize

theorem groupSize_value : groupSize = 1024 := by
  show 16384 / 16 = 1024
  rfl

theorem groupBound_zero : groupBound 0 = 0 := by
  show 0 * 1024 = 0
  rfl

theorem groupBound_last : groupBound experts = fEx := by
  show 16 * (16384 / 16) = 16384
  rfl

theorem groupBound_mono (g : Nat) : groupBound g ≤ groupBound (g + 1) := by
  show g * 1024 ≤ (g + 1) * 1024
  omega

/-! ### Graft slice ledger

A grafted expert for donor layer `ell`, group `g` stores
`key[G, :d_bb]` and `value[:d_bb, G]`: two tensors of `groupSize * dBB`
parameters each, and nothing else — deterministic grafting adds zero
parameters. One token activates one expert per donor layer. -/

def slicePerLayer : Nat := 2 * dBB * groupSize

theorem slicePerLayer_value : slicePerLayer = 4194304 := by
  show 2 * 2048 * 1024 = 4194304
  rfl

def expertSliceParams : Nat := lEx * slicePerLayer

theorem expertSliceParams_value : expertSliceParams = 255852544 := by
  show 61 * (2 * 2048 * 1024) = 255852544
  rfl

theorem truncated_key_elems : groupSize * dBB = 2097152 := by
  show 1024 * 2048 = 2097152
  rfl

theorem truncated_value_elems : dBB * groupSize = 2097152 := by
  show 2048 * 1024 = 2097152
  rfl

/-- E-parametric slice budget (the `--experts` knob), worst case: one slice
per donor layer with the largest group. -/
def expertSliceParamsFor (e : Nat) : Nat := lEx * 2 * dBB * (fEx / e)

theorem expertSliceParamsFor_sixteen : expertSliceParamsFor 16 = 255852544 := by
  show 61 * 2 * 2048 * (16384 / 16) = 255852544
  rfl

theorem expertSliceParamsFor_eight : expertSliceParamsFor 8 = 511705088 := by
  show 61 * 2 * 2048 * (16384 / 8) = 511705088
  rfl

theorem expertSliceParamsFor_thirtytwo : expertSliceParamsFor 32 = 127926272 := by
  show 61 * 2 * 2048 * (16384 / 32) = 127926272
  rfl

theorem expertSliceParamsFor_pos (e : Nat) (he0 : 0 < e) (he : e ≤ fEx) :
    0 < expertSliceParamsFor e := by
  show 0 < 61 * 2 * 2048 * (16384 / e)
  have hd : 0 < 16384 / e := Nat.div_pos he he0
  exact Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (by decide) (by decide)) (by decide)) hd

/-! ### Dense checkpoint ledgers

Tensor-for-tensor with the engine loader: per layer `ln1/ln2` (weight+bias),
six `att.x_*` vectors, four full C2C attention matrices, `w0 + w1/w2`,
`a0 + a1/a2`, `g1/g2`, `k_k`, `k_a`, `r_k`, `att.ln_x` (weight+bias),
`ffn.x_k`, `ffn.key/value`; `ln0` on layer 0 only; `att.v0/v1/v2` on layers
greater than 0 only; globals are `emb`, `ln_out` (weight+bias), `head`. -/

def denseLayer0 (d f r : Nat) : Nat :=
  4 * d + 2 * d + 6 * d + 4 * d * d
    + (d + 2 * d * r) + (d + 2 * d * r) + 2 * d * r
    + 3 * d + 2 * d + d + 2 * d * f

def denseLayerN (d f r : Nat) : Nat :=
  4 * d + 6 * d + 4 * d * d
    + (d + 2 * d * r) + (d + 2 * d * r) + 2 * d * r
    + 3 * d + 2 * d + (d + 2 * d * r) + d + 2 * d * f

def denseGlobals (d v : Nat) : Nat := v * d + 2 * d + v * d

def denseParams (d f r l v : Nat) : Nat :=
  denseLayer0 d f r + (l - 1) * denseLayerN d f r + denseGlobals d v

def backboneParams : Nat :=
  denseParams dBB fBB (rankOf dBB) bandCount vocab

theorem backboneParams_value : backboneParams = 1527142400 := by
  show denseParams 2048 8192 (2048 / 16) 24 65536 = 1527142400
  rfl

def donorParams : Nat :=
  denseParams dEx fEx (rankOf dEx) lEx vocab

theorem donorParams_value : donorParams = 13332160512 := by
  show denseParams 4096 16384 (4096 / 16) 61 65536 = 13332160512
  rfl

/-! ### Activation budget

Per token: the whole backbone plus one expert slice per donor layer. Gate
tables are reported separately (they are not activation-path weights of the
dense model; the runtime reads them once per step). -/

def gateParams : Nat := lEx * experts * dBB

theorem gateParams_value : gateParams = 1998848 := by
  show 61 * 16 * 2048 = 1998848
  rfl

def activeParams : Nat := backboneParams + expertSliceParams

theorem activeParams_value : activeParams = 1782994944 := by
  unfold activeParams
  rw [backboneParams_value, expertSliceParams_value]

theorem activeParams_le_two_pow31 : activeParams ≤ 2 ^ 31 := by
  rw [activeParams_value]
  decide

/-- The active budget is linear in the donor layer count (E-parametric). -/
def activeParamsFor (e : Nat) : Nat := backboneParams + expertSliceParamsFor e

theorem activeParamsFor_sixteen : activeParamsFor 16 = 1782994944 := by
  unfold activeParamsFor
  rw [expertSliceParamsFor_sixteen, backboneParams_value]

/-! ### Pack ledger

Unique parameter values stored for deployment: backbone + donor + gates.
Expert slices are cuts of the donor, so they add nothing beyond it. -/

def packParams : Nat := backboneParams + donorParams + gateParams

theorem packParams_value : packParams = 14861301760 := by
  unfold packParams
  rw [backboneParams_value, donorParams_value, gateParams_value]

theorem packParams_ge_active : activeParams ≤ packParams := by
  rw [activeParams_value, packParams_value]
  omega

end Strata
