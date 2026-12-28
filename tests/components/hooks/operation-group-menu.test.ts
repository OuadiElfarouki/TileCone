import { beforeEach, describe, expect, it } from "vitest";
import { operationGroupMenuSpec, type OperationGroupAction } from "../../../src/components/hooks/useOperationGroupMenu";
import { useStore } from "../../../src/state/store";
import type { MenuAction, MenuInfo } from "../../../src/view/menu";

const S = () => useStore.getState();
const id = (name: string) => S().resolved!.topo.find((node) => S().resolved!.tensors[node.outputs[0]].name === name)!.id;
const spec = (ids: readonly string[]) => operationGroupMenuSpec(S().resolved!, S().operationGroups, ids).spec;
const action = (ids: readonly string[], key: OperationGroupAction) =>
  spec(ids).find((entry): entry is MenuAction<OperationGroupAction> => entry.kind === "action" && entry.id === key)!;
const info = (ids: readonly string[]) => spec(ids).filter((entry): entry is MenuInfo => entry.kind === "info");

beforeEach(() => {
  S().applyDSL("X = Tensor(8)\nA = relu(X)\nB = relu(A)\nC = relu(B)\nD = relu(X)\n");
});

describe("the operation group menu", () => {
  it("offers Group for operations that can form one, and nothing else", () => {
    expect(action([id("A"), id("B")], "group").disabled).toBe(false);
    for (const key of ["disclosure", "rename", "ungroup"] as const) {
      expect(action([id("A"), id("B")], key).disabled).toBe(true);
      expect(action([id("A"), id("B")], key).title).toBe("Select operations from one group");
    }
    expect(info([id("A"), id("B")])).toEqual([]);
  });

  it("names the operations in the way on its info line", () => {
    const group = action([id("A"), id("C")], "group");
    expect(group.disabled).toBe(true);
    expect(group.title).toContain("B lies between");
    expect(info([id("A"), id("C")])).toEqual([{ kind: "info", label: group.title, title: group.title }]);
  });

  it("acts on the group that holds the selection, and folds or unfolds it", () => {
    S().createOperationGroup([id("A"), id("B")], "Group 1");
    expect(action([id("A")], "disclosure")).toMatchObject({ label: "Fold on canvas", disabled: false });
    expect(action([id("A")], "rename").disabled).toBe(false);
    expect(action([id("A")], "ungroup").disabled).toBe(false);
    S().toggleOperationGroup(id("A"));
    expect(action([id("A"), id("B")], "disclosure").label).toBe("Unfold on canvas");
  });

  it("keeps the info line off a menu opened on a whole group", () => {
    S().createOperationGroup([id("A"), id("B")], "Group 1");
    const whole = S().operationGroups[0].nodeIds;
    expect(action(whole, "group").disabled).toBe(true);
    expect(info(whole)).toEqual([]);
    // A selection the reader built that reaches into the group still says why.
    expect(info([id("B"), id("C")]).length).toBe(1);
  });
});
