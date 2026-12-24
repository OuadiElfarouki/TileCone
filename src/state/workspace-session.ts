import type { StoreApi } from "zustand";
import { compile } from "./compile-epoch";
import { decodeWorkspace, isWorkspaceHash, linkToRestore } from "./share";
import type { RestoreOutcome, State, WorkspaceRestore } from "./types";
import { parseWorkspaceDocument, sameSavedWorkspace, serializeWorkspace } from "./workspace-document";

export const AUTOSAVE_KEY = "tilecone.workspace.v1";
export const RECOVERY_KEY = "tilecone.workspace.recovery";
type StorageAccess = () => Pick<Storage, "getItem" | "setItem">;

/** An error's message, without the full stop the sentence around it supplies. */
export const reasonText = (error: unknown): string =>
  (error instanceof Error ? error.message : String(error)).replace(/\.$/, "");

/** Called once outside React's StrictMode effects. A link or failed recovery
 * preserves the previous save in a second slot before replacing it. */
export function startWorkspaceSession(store: StoreApi<State>, hash: string, storage: StorageAccess) {
  let stopped = false;
  let ready = false;
  let dirty = false;
  let preserve = false;
  let expected: string | null = null;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const unavailable = (message?: string) => store.setState({ autosaveStatus: "unavailable",
    ...(message ? { workspaceNotice: message } : {}) });
  try { expected = storage().getItem(AUTOSAVE_KEY); } catch { unavailable(); }

  const flush = () => {
    clearTimeout(timer);
    if (!ready || stopped || !dirty) return;
    try {
      const target = storage();
      // A second tab must not silently overwrite this tab's recovery slot.
      if (target.getItem(AUTOSAVE_KEY) !== expected) {
        unavailable("Another tab changed the saved workspace. Export this tab to keep its work.");
        return;
      }
      const text = serializeWorkspace(store.getState());
      if (preserve && expected !== null) target.setItem(RECOVERY_KEY, expected);
      target.setItem(AUTOSAVE_KEY, text);
      expected = text;
      preserve = false;
      dirty = false;
      store.setState({ autosaveStatus: "saved" });
    } catch {
      unavailable();
    }
  };
  const unsubscribe = store.subscribe((state, previous) => {
    if (!ready || sameSavedWorkspace(state, previous)) return;
    if (state.graph !== previous.graph && expected !== null) preserve = true;
    dirty = true;
    store.setState({ autosaveStatus: "saving" });
    clearTimeout(timer);
    timer = setTimeout(flush, 300);
  });

  const initialized = (async () => {
    const attempt = async (workspace: WorkspaceRestore): Promise<RestoreOutcome> => {
      const pending = store.getState().restoreWorkspaceAsync(workspace);
      const epoch = compile.epoch;
      const outcome = await pending;
      return stopped || epoch !== compile.epoch ? { status: "cancelled" } : outcome;
    };
    let restored = false;
    let cancelled = false;
    let fromLink = false;
    /** The source of a link that decoded but did not restore, and its errors. */
    let refused: { dsl: string; failure: Extract<RestoreOutcome, { status: "failed" }> } | null = null;
    let savedProblem: string | null = null;
    const link = decodeWorkspace(hash);
    if (link) {
      const outcome = await attempt(linkToRestore(link));
      restored = fromLink = outcome.status === "restored";
      cancelled = outcome.status === "cancelled";
      if (outcome.status === "failed") refused = { dsl: link.dsl, failure: outcome };
      preserve = expected !== null;
    }
    if (!restored && !cancelled && expected !== null) {
      try {
        const outcome = await attempt(parseWorkspaceDocument(expected));
        restored = outcome.status === "restored";
        cancelled = outcome.status === "cancelled";
        if (outcome.status === "failed") throw new Error(outcome.reason);
      } catch (error) {
        preserve = true;
        savedProblem = `The saved workspace could not be restored: ${reasonText(error)}. Its recovery copy has been kept.`;
      }
    }
    if (!restored && !cancelled && !stopped) {
      const pending = store.getState().loadExampleAsync(0);
      const epoch = compile.epoch;
      await pending;
      cancelled = epoch !== compile.epoch;
    }
    if (stopped) return;
    // What the link described goes in the editor, where its errors can be read
    // and fixed. A draft typed since startup is the reader's and stays.
    const staged = refused !== null && !cancelled;
    if (refused && staged) {
      const { dsl, failure } = refused;
      store.setState({
        draftText: dsl,
        diagnostics: failure.diagnostics,
        diagnosticsSource: dsl,
        loadError: failure.diagnostics.length ? failure.reason : null,
      });
    }
    const shown = cancelled ? "" : ` The canvas shows ${restored ? "your saved workspace" : "an example"}.`;
    const linkProblem = refused
      ? `The link could not be restored: ${reasonText(refused.failure.reason)}.${staged ? " Its source is in the editor." : ""}${shown}`
      : !link && isWorkspaceHash(hash)
        ? `The link could not be read: it may be incomplete or from another version of the app.${shown}`
        : null;
    const notice = [linkProblem, savedProblem].filter(Boolean).join(" ");
    if (notice) store.setState({ workspaceNotice: notice });
    ready = true;
    if (restored && !fromLink) store.setState({ autosaveStatus: "saved" });
    // Once a link, or the source of one that failed, has been saved locally its
    // hash can be consumed, so refresh recovers subsequent edits rather than
    // reopening the original link.
    const consumed = fromLink || staged;
    if (consumed) { dirty = true; flush(); }
    // Editing during compilation cancels that response. Keep that new draft
    // without letting the startup fallback replace it, and keep the unrestored
    // save as the recovery copy.
    if (cancelled) { preserve ||= expected !== null; dirty = true; flush(); }
    return consumed && store.getState().autosaveStatus === "saved";
  })();
  return { initialized, flush, stop: () => { flush(); stopped = true; clearTimeout(timer); unsubscribe(); } };
}
