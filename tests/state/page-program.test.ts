import { beforeEach, describe, expect, it } from "vitest";
import { openPageProgram } from "../../src/state/page-program";
import { useStore } from "../../src/state/store";

const SOURCE = "A = Tensor(8, 8, dtype=float32)\nB = relu(A)\n";
const S = () => useStore.getState();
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
    for (const text of ["", "__TILECONE_PROGRAM__", JSON.stringify({ dsl: " " })]) {
      await openPageProgram(useStore, text);
      expect(S().loadError).toContain("The page's program could not be read");
      expect(S().dslText.trim()).toBe("");
      expect(S().panelCollapsed.left).toBe(false);
    }
  });
});
