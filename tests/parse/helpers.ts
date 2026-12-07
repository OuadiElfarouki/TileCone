import { Graph } from "../../src/core/graph";
import { compileDSL } from "../../src/parse/compiler";

/** The unresolved graph of a DSL program, through the compiler. Throws a
 * `CompilationError` whose message names the first diagnostic and its line. */
export const parseDSL = (text: string): Graph => compileDSL(text).graph;
