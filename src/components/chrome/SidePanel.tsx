import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useDismiss } from "../hooks/useDismiss";
import { fromBox } from "../../core/region";
import { EXAMPLES, exampleGroups, listedName } from "../../examples";
import { canvasTile } from "../../view/tensor/axis-grid";
import { workspaceToLink, shareTarget, type ShareTarget } from "../../state/share";
import { serializeWorkspace } from "../../state/workspace-document";
import { copyText } from "./clipboard";
import { download, WorkspaceFiles } from "./WorkspaceFiles";
import { opLabel } from "../../core/ops/index";
import { withNumbers } from "../../core/ops/kinds";
import { SUBSCRIPT_OP } from "../../parse/signatures";
import { useStore } from "../../state/store";
import { matchesShortcut, SHORTCUTS } from "../../view/shortcuts";
import { seedTile } from "../../view/tensor/tile-spec";
import { overlayTokens, withHints } from "../../view/dsl-highlight";
import { sameParameterizedSource, sourceParams } from "../../view/params";
import { ParamControls } from "./ParamControls";
import { graphIsInteractive, involvedTensorIds } from "../../view/workspace";
import type { SourceSpan } from "../../parse/source";
import type { CompilerDiagnostic } from "../../parse/compiler";

/**
 * Copies a link that restores this workspace - source, selection, analysis views,
 * tile detail and the tile plan. It sits with the source actions rather than in the header
 * because the source is most of what it encodes. A workspace too long for a
 * link copies nothing, and `onTooLong` says so where the reader can act on it.
 */
function ShareButton({ onTooLong }: {
  onTooLong: (target: Extract<ShareTarget, { kind: "too-long" }> | null) => void;
}): React.ReactElement {
  const [state, setState] = useState<"copied" | "failed" | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout>>();
  useEffect(() => () => clearTimeout(timer.current), []);

  return (
    <button
      className={`mini share-btn${state === "failed" ? " copy-failed" : ""}`}
      title="copy a link that restores this source, selection, graph layout, analysis views, and tile plans"
      aria-live="polite"
      onClick={async () => {
        // Read at click time rather than subscribing: the link is built from a
        // dozen pieces of state and none of them change how this button looks.
        const target = shareTarget(location.origin, location.pathname, workspaceToLink(useStore.getState()));
        clearTimeout(timer.current);
        if (target.kind === "too-long") {
          setState(null);
          onTooLong(target);
          return;
        }
        onTooLong(null);
        setState((await copyText(target.url)) ? "copied" : "failed");
        timer.current = setTimeout(() => setState(null), SHARE_FEEDBACK_MS);
      }}
    >
      {state === "copied" ? "link copied ✓" : state === "failed" ? "copy failed" : "share"}
    </button>
  );
}

const SHARE_FEEDBACK_MS = 1600;

/** Why Share copied nothing, and the file that carries the workspace instead. */
function ShareTooLong({ target, onDismiss }: {
  target: Extract<ShareTarget, { kind: "too-long" }>;
  onDismiss: () => void;
}): React.ReactElement {
  const [error, setError] = useState<string | null>(null);
  return (
    <div className="workspace-notice share-notice" role="status">
      <span>
        Nothing was copied: this workspace needs {target.length.toLocaleString()} characters
        and a link holds {target.limit.toLocaleString()}. Download it as a file instead;
        {" "}<b>open</b> restores it here or in another browser.
        {error && <span className="error"> {error}</span>}
      </span>
      <button
        className="mini"
        onClick={() => {
          try {
            download(serializeWorkspace(useStore.getState()), "tilecone-workspace.json");
            onDismiss();
          } catch (e) {
            setError(e instanceof Error ? e.message : "Could not export this workspace.");
          }
        }}
      >
        download workspace
      </button>
      <button className="mini" onClick={onDismiss} title="dismiss" aria-label="dismiss">×</button>
    </div>
  );
}

/** One diagnostic: a link to what it underlines while its source is the
 * editor's text, plain text once the text has changed under it. */
function DiagnosticEntry({ diagnostic, current, onShow }: {
  diagnostic: CompilerDiagnostic;
  current: boolean;
  onShow: (span: SourceSpan) => void;
}): React.ReactElement {
  const body = (
    <>
      <b>line {diagnostic.span.start.line}: </b>
      {diagnostic.message}
    </>
  );
  return current ? (
    <button type="button" className="diag" title="select this in the source" onClick={() => onShow(diagnostic.span)}>
      {body}
    </button>
  ) : (
    <span className="diag stale">{body}</span>
  );
}

const StaleNote = (): React.ReactElement => (
  <span className="diag muted">Edited since this run, so these no longer point into the source; run to update them.</span>
);

/** The graph source, editable in place. Ctrl/Cmd+Enter runs it. */
function SourceEditor({ parametersActive }: { parametersActive: boolean }): React.ReactElement {
  const dslText = useStore((s) => s.dslText);
  const text = useStore((s) => s.draftText);
  const setText = useStore((s) => s.setDraftText);
  const applyDSLAsync = useStore((s) => s.applyDSLAsync);
  const compiling = useStore((s) => s.compiling);
  const loadError = useStore((s) => s.loadError);
  const diagnostics = useStore((s) => s.diagnostics);
  const diagnosticsSource = useStore((s) => s.diagnosticsSource);
  const built = useStore((s) => s.resolved !== null);
  const [ranAt, setRanAt] = useState(0);
  const [shareTooLong, setShareTooLong] =
    useState<Extract<ShareTarget, { kind: "too-long" }> | null>(null);
  // The notice describes the source Share was pressed on; a new build retires it.
  useEffect(() => setShareTooLong(null), [dslText]);
  const taRef = useRef<HTMLTextAreaElement>(null);
  const highlightRef = useRef<HTMLPreElement>(null);
  // Each size parameter used by the built graph has its line marked for the note
  // that points at its value box. The marker is empty, so the layer still
  // matches the textarea; the lines are found in the draft, the names in the build.
  const shapeParameters = useStore((s) => s.resolved?.shapeParameters);
  const usedParameters = useMemo(() => new Set(shapeParameters), [shapeParameters]);
  const highlighted = useMemo(
    () => withHints(
      overlayTokens(text),
      parametersActive
        ? sourceParams(text).filter((param) => usedParameters.has(param.name)).map((param) => param.lineEnd)
        : []
    ),
    [text, usedParameters, parametersActive]
  );

  // Two ways to owe a run: the text has moved away from what was built, or the
  // app has not installed its initial graph yet.
  const dirty = text !== dslText;
  const unbuilt = dirty || !built;
  // Errors belong to a run that failed; warnings to the program that built.
  const errors = diagnostics.filter((d) => d.severity === "error");
  const warnings = diagnostics.filter((d) => d.severity === "warning");
  // Spans are offsets into the text that was run. After any edit they may
  // point at different code, so they stop being links until the next run.
  const current = text === diagnosticsSource;
  const run = () => {
    if (compiling) return;
    void applyDSLAsync(text).then((installed) => {
      if (installed) setRanAt(Date.now());
    });
  };

  /* The overlay carries the ink for a caret it cannot see, so it has to hold
     the textarea's scroll offset exactly. The scroll event covers the usual
     case; this covers the one it does not, where new text shortens the box and
     the browser clamps the offset, which it reports only after the commit. */
  const syncScroll = () => {
    const ta = taRef.current;
    const highlight = highlightRef.current;
    if (!ta || !highlight) return;
    highlight.scrollTop = ta.scrollTop;
    highlight.scrollLeft = ta.scrollLeft;
  };
  useLayoutEffect(syncScroll, [text]);

  /* A diagnostic selects what it underlines. Offered only while the editor
     holds exactly the text that was run, so the span's offsets are the text's
     own: selecting by position after an edit above it would select unrelated
     code, which is worse than saying the diagnostic is out of date. */
  const showDiagnostic = (span: SourceSpan) => {
    const ta = taRef.current;
    if (!ta || ta.value !== diagnosticsSource) return;
    ta.focus();
    ta.setSelectionRange(span.start.offset, span.end.offset);
    const lineHeight = parseFloat(getComputedStyle(ta).lineHeight) || 16;
    const top = (span.start.line - 1) * lineHeight;
    if (top < ta.scrollTop || top + lineHeight > ta.scrollTop + ta.clientHeight)
      ta.scrollTop = Math.max(0, top - ta.clientHeight / 3);
    syncScroll();
  };

  return (
    <>
      <div className="source-editor">
        <pre className="source-highlight" ref={highlightRef} aria-hidden="true">
          {highlighted.map((token, index) => (
            <span key={index} className={`syntax-${token.kind}`}>{token.text}</span>
          ))}
        </pre>
        <textarea
          ref={taRef}
          className={loadError ? "source error-state" : "source"}
          value={text}
          aria-label="graph source"
          aria-invalid={!!loadError}
          aria-describedby="source-status"
          aria-errormessage={loadError ? "source-status" : undefined}
          spellCheck={false}
          onChange={(e) => setText(e.target.value)}
          onScroll={syncScroll}
          onKeyDown={(e) => {
            if (matchesShortcut(e.nativeEvent, SHORTCUTS.run)) {
              e.preventDefault();
              run();
            }
          }}
        />
      </div>
      <div className="source-actions">
        <button className="run-btn primary" onClick={run} disabled={compiling || (!unbuilt && !loadError)}>
          ▶ run
        </button>
        <ShareButton onTooLong={setShareTooLong} />
        <span
          className="source-status"
          id="source-status"
          role={loadError ? "alert" : "status"}
          aria-live={loadError ? "assertive" : "polite"}
        >
          {compiling ? (
            <span className="muted">building graph…</span>
          ) : errors.length ? (
            /* Every independent error, not just the first. The compiler finds
               them in one pass, and showing one at a time would put the author
               back on the fix-and-recompile loop that collecting exists to
               end. */
            <span className="error">
              {errors.length > 1 && (
                <b>{errors.length} errors · </b>
              )}
              {errors.map((d, i) => (
                <DiagnosticEntry key={i} diagnostic={d} current={current} onShow={showDiagnostic} />
              ))}
              {!current && <StaleNote />}
              {built && (
                <span className="diag muted">The canvas still shows the last graph that built.</span>
              )}
            </span>
          ) : loadError ? (
            <span className="error">{loadError}</span>
          ) : dirty ? (
            <span className="muted">unrun changes · ⌘/ctrl+↵</span>
          ) : !built ? (
            <span className="muted">not built yet · ⌘/ctrl+↵</span>
          ) : ranAt ? (
            <span className="ok">✓ graph built</span>
          ) : (
            <span className="muted">⌘/ctrl+↵ to run</span>
          )}
          {!compiling && !errors.length && warnings.length > 0 && (
            <span className="warning">
              <b>{warnings.length} warning{warnings.length === 1 ? "" : "s"}{dirty ? " in the built graph" : ""}</b>
              {warnings.map((d, i) => (
                <DiagnosticEntry key={i} diagnostic={d} current={current} onShow={showDiagnostic} />
              ))}
              {!current && <StaleNote />}
            </span>
          )}
        </span>
      </div>
      {shareTooLong && <ShareTooLong target={shareTooLong} onDismiss={() => setShareTooLong(null)} />}
      <WorkspaceFiles />
    </>
  );
}

/** Prototype-style operation list. Clicking a row probes its first output. */
function Operations(): React.ReactElement {
  const interactive = useStore(graphIsInteractive);
  const resolved = useStore((s) => s.resolved);
  const setFocusNode = useStore((s) => s.setFocusNode);
  const setSelectedOp = useStore((s) => s.setSelectedOp);
  const selectedOp = useStore((s) => s.selectedOp);
  const backwardRes = useStore((s) => s.backwardRes);
  const forwardRes = useStore((s) => s.forwardRes);
  const direction = useStore((s) => s.direction);
  const selection = useStore((s) => s.selection);
  const perBox = useStore((s) => s.perBox);
  const hiddenBoxes = useStore((s) => s.hiddenBoxes);
  const setSelection = useStore((s) => s.setSelection);

  if (!resolved) return <p className="hint">no graph</p>;
  if (!interactive) return <p className="hint">Run the source to load operations.</p>;

  /* The same set the canvas lights, so hiding a cone dims its operations here
     too rather than leaving the list on the union of both directions. */
  const involved = involvedTensorIds(selection, backwardRes, forwardRes, perBox, hiddenBoxes, direction);

  // The row names an operation, so the viewport goes to the operator. The
  // starter tile still lands on its first output, which is where a cone has to
  // begin - the two were the same request while only tensors could be focused.
  const probe = (nodeId: string, tensorId: string) => {
    if (!graphIsInteractive(useStore.getState())) return;
    const shape = resolved.tensors[tensorId].resolved;
    // Framed with its operands, not centred at the current scale: in a graph
    // fitted whole the operator alone is too small to read.
    setFocusNode({ kind: "op", id: nodeId, frame: "operands" });
    // `setSelection` below lights the row for whatever produced the tensor it
    // lands on, which for an operation's own output is this row - but only when
    // the tile is actually placed. A degenerate output takes the early return,
    // and the click should still show which row was pressed.
    setSelectedOp(nodeId);
    if (shape.some((extent) => extent <= 0)) return;
    const state = useStore.getState();
    const tile = seedTile(shape, state.viewCfgs[tensorId], canvasTile(resolved, tensorId, state));
    setSelection(
      tensorId,
      fromBox(shape.map((extent, axis) => ({ lo: 0, hi: Math.min(tile[axis], extent) }))),
      "replace"
    );
  };

  return (
    <div className="operation-list">
      {resolved.topo.map((node) => {
        const outputs = node.outputs.map((id) => resolved.tensors[id]);
        const hot = [...node.inputs, ...node.outputs].some((id) => involved.has(id));
        const inputs = node.inputs.map((id) => resolved.tensors[id].name);
        // A slice is written as a subscript, so it is listed as one.
        const call = node.op === SUBSCRIPT_OP ? `${inputs[0]}[…]` : `${opLabel(node)}(${withNumbers(node.attrs.numbers, inputs).join(", ")})`;
        const signature = `${outputs.map((t) => t.name).join(", ")} = ${call}`;
        const meta = outputs
          .map((t) => `[${t.resolved.join(" × ")}] ${t.dtype}`)
          .join(" · ");
        return (
          <button
            key={node.id}
            className={`operation-row${involved.size ? (hot ? " hot" : " dim") : ""}${
              node.id === selectedOp ? " selected" : ""
            }`}
            aria-current={node.id === selectedOp || undefined}
            title={`select a starter tile on ${outputs[0].name}\n${JSON.stringify(node.attrs)}`}
            onClick={() => probe(node.id, outputs[0].id)}
          >
            <i />
            <span>
              <code>{signature}</code>
              <small>{meta}</small>
            </span>
          </button>
        );
      })}
    </div>
  );
}

/**
 * The sample picker is a menu rather than a row of chips. Eight names wrapped
 * to three lines above the operation list and read as a control surface with
 * more weight than it has: the examples are a way in, not part of the answer.
 * It is drawn from the same parts as everything else here - a bordered trigger
 * that goes accent when open, a floating surface at the popover radius - so it
 * is a smaller version of the panel, not a native widget dropped into it.
 *
 * It sits above the editor, since what it does is fill the editor. The menu
 * lists every sample at once under its group's heading, so no row is cut by
 * the menu's edge; only a window too short for the whole list scrolls it.
 */
const SAMPLE_GROUPS = exampleGroups();
/** The samples in the order the menu lists them, which the arrows walk. */
const SAMPLE_ORDER = SAMPLE_GROUPS.flatMap((group) => group.indices);

function ExamplePicker(): React.ReactElement {
  const exampleIndex = useStore((s) => s.exampleIndex);
  const draftText = useStore((s) => s.draftText);
  const stageExample = useStore((s) => s.stageExample);
  const [open, setOpen] = useState(false);
  // Which row the keyboard is on. It follows the current example when the menu
  // opens, so ↓ from a loaded example moves to the next one rather than to the
  // top of the list.
  const [active, setActive] = useState(0);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const listRef = useRef<HTMLDivElement>(null);

  // Two different questions, and the picker answers both at once. What is *in
  // the editor* names the trigger; what is actually *built* takes the accent.
  // Between picking and running they disagree, and that gap is the point: the
  // menu proposes a source, the run button commits it.
  const staged = EXAMPLES.findIndex((ex) => ex.dsl === draftText);
  const current = staged >= 0 ? EXAMPLES[staged] : null;

  useDismiss(open, [rootRef], () => setOpen(false));

  useEffect(() => {
    // Without scrolling: focus can land before the height cap does, and the
    // full-height list would scroll the panel to show itself.
    if (open) listRef.current?.focus({ preventScroll: true });
  }, [open]);

  /* The whole list, unless the panel ends first: then the menu stops a
     margin short of it and scrolls, faded at the edge it continues past. The
     panel's edge rather than the window's, since the panel clips the menu. */
  const [room, setRoom] = useState<number | null>(null);
  const [more, setMore] = useState({ above: false, below: false });
  const measure = () => {
    const list = listRef.current;
    if (!list) return;
    setMore({ above: list.scrollTop > 1, below: list.scrollTop + list.clientHeight < list.scrollHeight - 1 });
  };
  useLayoutEffect(() => {
    if (!open || !triggerRef.current) return;
    const clip = triggerRef.current.closest(".side-panel-scroll")?.getBoundingClientRect().bottom ?? window.innerHeight;
    setRoom(Math.max(120, Math.min(clip, window.innerHeight) - triggerRef.current.getBoundingClientRect().bottom - 16));
  }, [open]);
  useLayoutEffect(measure, [open, room]);

  /* With a short window the keyboard can walk the highlight out of view.
     Follow it, scrolling the menu only: `scrollIntoView` would also scroll
     the panel and take the trigger off screen. Only as far as needed, so a
     pointer-driven change does not jump the list under the cursor. */
  useEffect(() => {
    const list = listRef.current;
    const row = document.getElementById(`example-option-${active}`);
    if (!open || !list || !row) return;
    const top = row.offsetTop;
    const bottom = top + row.offsetHeight;
    if (top < list.scrollTop) list.scrollTop = top;
    else if (bottom > list.scrollTop + list.clientHeight) list.scrollTop = bottom - list.clientHeight;
  }, [open, active, room]);

  const show = () => {
    setActive(staged >= 0 ? staged : SAMPLE_ORDER[0]);
    setOpen(true);
  };

  /** Focus goes back to the trigger only when the keyboard made the choice:
   *  a pointer choice leaves nothing holding the keys (`useFocusPolicy`). */
  const choose = (index: number, refocus: boolean) => {
    if (index !== staged) stageExample(index);
    setOpen(false);
    if (refocus) triggerRef.current?.focus();
  };

  const onListKeyDown = (e: React.KeyboardEvent) => {
    const n = SAMPLE_ORDER.length;
    const step = (delta: number) => {
      e.preventDefault();
      setActive((i) => SAMPLE_ORDER[(SAMPLE_ORDER.indexOf(i) + delta + n) % n]);
    };
    if (e.key === "ArrowDown") step(1);
    else if (e.key === "ArrowUp") step(-1);
    else if (e.key === "Home") { e.preventDefault(); setActive(SAMPLE_ORDER[0]); }
    else if (e.key === "End") { e.preventDefault(); setActive(SAMPLE_ORDER[n - 1]); }
    else if (e.key === "Enter" || e.key === " ") { e.preventDefault(); choose(active, true); }
    else if (e.key === "Escape") {
      e.preventDefault();
      setOpen(false);
      triggerRef.current?.focus();
    } else if (e.key === "Tab") setOpen(false);
  };

  return (
    <div className="example-picker" ref={rootRef}>
      <span className="side-kicker" id="example-picker-label">sample graphs</span>
      <div className="example-menu">
        <button
          ref={triggerRef}
          className={`example-trigger${open ? " on" : ""}`}
          aria-haspopup="listbox"
          aria-expanded={open}
          aria-controls={open ? "example-options" : undefined}
          aria-labelledby="example-picker-label example-picker-value"
          title={
            current
              ? exampleIndex === staged
                ? `${current.name} · running`
                : `${current.name} · loaded, not run yet`
              : "load one of the sample graphs into the editor"
          }
          onClick={() => (open ? setOpen(false) : show())}
          onKeyDown={(e) => {
            if (!open && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
              e.preventDefault();
              show();
            }
          }}
        >
          <span
            id="example-picker-value"
            className={`example-current${current ? "" : " none"}${
              current && exampleIndex === staged ? " built" : ""
            }`}
          >
            {current ? current.name : "custom source"}
          </span>
          <i aria-hidden="true">▾</i>
        </button>
        {open && (
          <div
            id="example-options"
            className={`example-options${more.above ? " more-above" : ""}${more.below ? " more-below" : ""}`}
            role="listbox"
            tabIndex={-1}
            ref={listRef}
            style={room === null ? undefined : { maxHeight: room }}
            aria-labelledby="example-picker-label"
            aria-activedescendant={`example-option-${active}`}
            onKeyDown={onListKeyDown}
            onScroll={measure}
          >
            {SAMPLE_GROUPS.map((group) => (
              <div key={group.title} role="group" aria-labelledby={`example-group-${group.title}`}>
                <div className="example-group" id={`example-group-${group.title}`} role="presentation">
                  {group.title}
                </div>
                {group.indices.map((index) => (
                  <div
                    key={EXAMPLES[index].name}
                    id={`example-option-${index}`}
                    role="option"
                    // The widget's value is what it would run, not what is running.
                    aria-selected={staged === index}
                    className={`example-option${index === active ? " active" : ""}${
                      exampleIndex === index ? " on" : ""
                    }${staged === index && exampleIndex !== index ? " staged" : ""}`}
                    onPointerEnter={() => setActive(index)}
                    onClick={() => choose(index, false)}
                  >
                    <span>{listedName(EXAMPLES[index])}</span>
                  </div>
                ))}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

export function SidePanel(): React.ReactElement {
  const sourcePending = useStore((s) => !graphIsInteractive(s));
  const builtText = useStore((s) => s.dslText);
  const draft = useStore((s) => s.draftText);
  const parametersActive = useMemo(() => sameParameterizedSource(builtText, draft), [builtText, draft]);
  return (
    <aside className="side-panel" aria-label="Graph source and operations">
      <div className="side-panel-scroll">
        <header className="source-heading">
          <h2 className="panel-title">Graph source</h2>
        </header>
        <ExamplePicker />
        <div className="source-workspace">
          <SourceEditor parametersActive={parametersActive} />
          {/* Keyed by the built text: the boxes belong to one build, and the
              next run replaces them with its own values. */}
          {parametersActive && <ParamControls key={builtText} />}
        </div>

        <div className="side-divider" />
        <details
          className={`operations-section${sourcePending ? " pending" : ""}`}
          title={sourcePending ? "Operations from the currently built graph" : undefined}
        >
          <summary className="operations-heading">
            <h3 className="panel-title">Operations</h3>
            {sourcePending && <span className="operations-pending">built graph</span>}
          </summary>
          <Operations />
        </details>
      </div>
    </aside>
  );
}
