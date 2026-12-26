import { useMemo } from "react";
import { useStore } from "../../state/store";
import type { CanvasGrid } from "../../view/tensor/axis-grid";

/** The canvas grid setting and the tiles per named size, as one stable value. */
export function useCanvasGrid(): CanvasGrid {
  const gridTile = useStore((s) => s.gridTile);
  const axisTiles = useStore((s) => s.axisTiles);
  return useMemo(() => ({ gridTile, axisTiles }), [gridTile, axisTiles]);
}
