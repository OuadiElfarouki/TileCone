import { describe, expect, it } from "vitest";
import { withMarksMenu, type MenuSpec } from "../../src/view/menu";

const action = <A extends string>(id: A, disabled = false) => ({ kind: "action" as const, id, label: id, title: id, disabled });
const own: MenuSpec<"resize"> = [action("resize", true)];
const read = (spec: MenuSpec<string, string>) => spec.map((entry) => (entry.kind === "separator" ? "-" : entry.label));

describe("the menu of a tensor drawn with the marks", () => {
  it("heads each part with what it acts on, and leaves out marks' entries that do not apply", () => {
    const marks: MenuSpec<"group" | "ungroup"> = [action("group"), action("ungroup", true)];
    expect(read(withMarksMenu(marks, 2, own, "Qp"))).toEqual(["2 operations marked", "group", "-", "tensor Qp", "resize"]);
  });

  it("keeps a refused Group, and the tensor's own entries as they are", () => {
    const marks: MenuSpec<"group"> = [action("group", true)];
    expect(read(withMarksMenu(marks, 2, own, "Qp"))).toEqual(["2 operations marked", "group", "-", "tensor Qp", "resize"]);
  });
});
