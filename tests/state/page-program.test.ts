import { beforeEach, describe, expect, it } from "vitest";
import { openPageProgram } from "../../src/state/page-program";
import { useStore } from "../../src/state/store";
import { parseWorkspaceDocument, serializeWorkspace } from "../../src/state/workspace-document";

const SOURCE = "A = Tensor(8, 8, dtype=float32)\nB = relu(A)\n";
const S = () => useStore.getState();
/** The fixtures of the Python exporter: a program, and beside it the groups that its page names. */
const FIXTURES = import.meta.glob("../fixtures/pytorch/*", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
const PROGRAMS = Object.keys(FIXTURES).filter((file) => file.endsWith(".tc"))
  .map((file) => [file.split("/").pop()!, FIXTURES[file], JSON.parse(FIXTURES[file.replace(/tc$/, "json")]).groups] as const);
beforeEach(() => useStore.setState(useStore.getInitialState(), true));

describe("a page written for one program", () => {
  it("opens it on its output with the source panel closed and nothing about saving", async () => {
    await openPageProgram(useStore, JSON.stringify({ dsl: SOURCE }));
    expect(S().dslText).toBe(SOURCE);
    expect(S().draftText).toBe(SOURCE);
    expect(S().selection?.parts.map((part) => part.tensorId)).toEqual(["B"]);
    expect(S().panelCollapsed).toEqual({ left: true, right: false });
    expect(S()).toMatchObject({ inProgramPage: true, autosaveStatus: null, workspaceNotice: null, loadError: null });
  });

  it("makes groups of the submodules it names, as part of opening", async () => {
    const dsl = `${SOURCE}C = exp(B)\nD = add(C, B)\n`;
    await openPageProgram(useStore, JSON.stringify({ dsl, groups: [{ name: "mlp", operations: ["B", "C"] }] }));
    expect(S().operationGroups).toMatchObject([{ name: "mlp", collapsed: false }]);
    expect(S().operationGroups[0].nodeIds).toHaveLength(2);
    // Nothing to undo.
    expect(S().workspaceHistory).toEqual([]);
  });

  it.each(PROGRAMS)("%s opens again from the workspace it exports, with its groups", async (_, dsl, groups) => {
    await openPageProgram(useStore, JSON.stringify({ dsl, groups }));
    expect(S()).toMatchObject({ loadError: null, workspaceNotice: null });
    const { operationGroups, resolved } = S(), saved = serializeWorkspace(S());
    // Each group holds what the exporter listed under its name.
    const listed = groups.map(({ name, operations }: { name: string; operations: string[] }) => `${name}: ${[...operations].sort()}`);
    for (const { name, nodeIds } of operationGroups)
      expect(listed).toContain(`${name}: ${nodeIds.map((id) => resolved!.nodes.find((node) => node.id === id)!.outputs[0]).sort()}`);
    useStore.setState(useStore.getInitialState(), true);
    expect(await S().restoreWorkspaceAsync(parseWorkspaceDocument(saved))).toMatchObject({ status: "restored" });
    expect(S().operationGroups).toEqual(operationGroups);
  });

  it("opens the program without the groups it cannot read, and says so", async () => {
    const dsl = `${SOURCE}C = exp(B)\nD = add(C, B)\n`, mlp = { name: "mlp", operations: ["B", "C"] };
    const broken = [null, 7, "mlp", {}, { name: "mlp" }, { name: 1, operations: ["B", "C"] }, { name: " ", operations: ["B", "C"] },
      { name: "mlp", operations: "BC" }, { name: "mlp", operations: ["B", null] }];
    for (const groups of [null, {}, "mlp", ...broken.map((group) => [group, mlp])]) {
      useStore.setState(useStore.getInitialState(), true);
      await openPageProgram(useStore, JSON.stringify({ dsl, groups }));
      expect(S().selection?.parts.map((part) => part.tensorId)).toEqual(["D"]);
      expect(S().operationGroups.map((group) => group.name)).toEqual(Array.isArray(groups) ? ["mlp"] : []);
      expect(S()).toMatchObject({ loadError: null, workspaceNotice: expect.stringContaining("could not be read") });
    }
  });

  it("opens the source panel on a program that does not compile", async () => {
    const dsl = "A = Tensor(8)\nB = relux(A)\n";
    await openPageProgram(useStore, JSON.stringify({ dsl }));
    // An export then holds this program, and not the sample the store starts with.
    expect(S()).toMatchObject({ dslText: dsl, draftText: dsl, resolved: null });
    expect(S().diagnosticsSource).toBe(dsl);
    expect(S().diagnostics[0].message).toContain("relux");
    expect(S().panelCollapsed.left).toBe(false);
  });

  it("keeps the program when it is edited before it is built", async () => {
    // Without a Worker the build ends at once, so stand in for the one an edit cancels.
    useStore.setState({ restoreWorkspaceAsync: async () => {
      expect(S().draftText).toBe(SOURCE);
      S().setDraftText(`${SOURCE}C = exp(B)\n`);
      return { status: "cancelled" };
    } });
    await openPageProgram(useStore, JSON.stringify({ dsl: SOURCE }));
    expect(S()).toMatchObject({ dslText: SOURCE, draftText: `${SOURCE}C = exp(B)\n`, resolved: null, compiling: false });
    expect(await S().applyDSLAsync(S().draftText)).toBe(true);
    expect(Object.keys(S().resolved!.tensors)).toContain("C");
  });

  it("says so when the page holds no program", async () => {
    for (const text of ["", "__TILECONE_PROGRAM__", JSON.stringify({ dsl: " " }), "null", "{}", JSON.stringify({ dsl: 1 })]) {
      await openPageProgram(useStore, text);
      expect(S().loadError).toContain("The page's program could not be read");
      expect(S().dslText.trim()).toBe("");
      expect(S().panelCollapsed.left).toBe(false);
    }
  });
});
