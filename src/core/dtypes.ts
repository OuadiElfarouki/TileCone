/**
 * Canonical scalar types understood by the graph, DSL, and metric engine.
 *
 * `i64` is the usual type of index tensors in model code, and writing one as
 * `i32` would halve its byte count everywhere a footprint is measured. `u8` is
 * the usual type of a quantised tensor's zero point.
 */
export const DTYPES = ["f32", "f16", "bf16", "f8", "i64", "i32", "u8", "i8", "bool"] as const;
export type DType = (typeof DTYPES)[number];

export const DTYPE_BYTES: Record<DType, number> = {
  f32: 4,
  f16: 2,
  bf16: 2,
  f8: 1,
  i64: 8,
  i32: 4,
  u8: 1,
  i8: 1,
  bool: 1,
};

/**
 * Promotion for operations that read more than one tensor, following PyTorch
 * (SYSTEM.md §Dtypes). Promotion decides only the result's dtype; bytes are
 * measured per tensor from its own dtype.
 *
 * - `bool` promotes to whatever it meets.
 * - Across families the category wins outright: `f16` with `i32` is `f16`.
 * - Integers order `i8 ~ u8 < i32 < i64`; floats `f8 < f16 ~ bf16 < f32`.
 * - Two distinct types of the same width promote to the next width up in their
 *   own family, since neither contains the other: `f16`/`bf16` to `f32`, and
 *   `i8`/`u8` to `i32`. This is the only case where the result is wider than
 *   both operands.
 */
export type DTypeFamily = "bool" | "int" | "float";
type Family = DTypeFamily;

const FAMILY: Record<DType, Family> = {
  bool: "bool",
  i8: "int",
  u8: "int",
  i32: "int",
  i64: "int",
  f8: "float",
  f16: "float",
  bf16: "float",
  f32: "float",
};

/** Rank within a family; only compared against members of the same family. */
const RANK: Record<DType, number> = {
  bool: 0,
  i8: 0,
  u8: 0,
  i32: 1,
  i64: 2,
  f8: 0,
  f16: 1,
  bf16: 1,
  f32: 2,
};

/**
 * Each family's types by rank, used only for the equal-rank case. Where a rank
 * holds two incomparable types the entry is one of them, which is never
 * consulted: the ladder is read at `rank + 1`, a rank the pair does not occupy.
 */
const LADDER: Record<Family, DType[]> = {
  bool: ["bool"],
  int: ["i8", "i32", "i64"],
  float: ["f8", "f16", "f32"],
};

/**
 * Which family a type belongs to. Exported because the lattice's laws hold only
 * within a family, and tests checking them should share this table rather than
 * keep a copy that can drift.
 */
export const dtypeFamily = (d: DType): DTypeFamily => FAMILY[d];

/** Least and greatest value of the integer dtypes narrower than a double's 53
 * bits of integer precision. `i64` is wider, so its bounds cannot be stated here. */
export const INTEGER_RANGE: Partial<Record<DType, readonly [number, number]>> = {
  i32: [-(2 ** 31), 2 ** 31 - 1],
  i8: [-128, 127],
  u8: [0, 255],
};

/** The narrowest type that holds both, per the lattice documented above. */
export function promoteDType(a: DType, b: DType): DType {
  if (a === b) return a;
  const fa = FAMILY[a];
  const fb = FAMILY[b];
  if (fa === "bool") return b;
  if (fb === "bool") return a;
  if (fa !== fb) return fa === "float" ? a : b;
  // Same family, different type: at equal rank neither operand can serve as the
  // result, so the join is the next width up in that same family.
  if (RANK[a] === RANK[b]) return LADDER[fa][RANK[a] + 1];
  return RANK[a] > RANK[b] ? a : b;
}

/** Fold `promoteDType` over a non-empty list. */
export function promoteDTypes(dtypes: DType[]): DType {
  if (!dtypes.length) throw new Error("promoteDTypes: no dtypes");
  return dtypes.reduce(promoteDType);
}
