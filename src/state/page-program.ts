import type { StoreApi } from "zustand";
import type { State } from "./types";
import { sourceWorkspace } from "./workspace-document";
import { reasonText } from "./workspace-session";

/** The element that holds the program in a page written by the Python package. */
export const PAGE_PROGRAM_ID = "tilecone-program";

/**
 * Open the program that the page carries, in place of a workspace session. Such
 * a page belongs to a notebook output or a file: it has nothing to restore, and
 * saving would mix the programs of pages that share one storage.
 */
export async function openPageProgram(store: StoreApi<State>, text: string): Promise<void> {
  // The canvas and the tiles answer the question. The source is one press away.
  store.setState((s) => ({ inProgramPage: true, dslText: "", draftText: "", panelCollapsed: { ...s.panelCollapsed, left: true } }));
  try {
    const { dsl } = JSON.parse(text) as { dsl: string };
    // Before the build, which the reader can interrupt by typing: the editor and
    // an export then hold this program and not the store's first sample.
    store.setState({ dslText: dsl, draftText: dsl });
    const outcome = await store.getState().restoreWorkspaceAsync(sourceWorkspace(dsl));
    if (outcome.status !== "failed") return;
    store.setState({ diagnostics: outcome.diagnostics, diagnosticsSource: dsl, loadError: outcome.reason });
  } catch (error) {
    store.setState({ loadError: `The page's program could not be read: ${reasonText(error)}.` });
  }
  store.setState((s) => ({ panelCollapsed: { ...s.panelCollapsed, left: false } }));
}
