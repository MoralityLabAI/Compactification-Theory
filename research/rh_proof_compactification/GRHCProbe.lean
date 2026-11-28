import Lean

open Lean

namespace GRHCProbe

def infoKind : ConstantInfo → String
  | .axiomInfo _ => "axiom"
  | .defnInfo _ => "definition"
  | .thmInfo _ => "theorem"
  | .opaqueInfo _ => "opaque"
  | .quotInfo _ => "quotient"
  | .inductInfo _ => "inductive"
  | .ctorInfo _ => "constructor"
  | .recInfo _ => "recursor"

def allowed (prefixes : Array String) (n : Name) : Bool :=
  prefixes.isEmpty || prefixes.any (fun p => n.toString.startsWith p)

def emit (env : Environment) (roots : Array Name) (maxDepth maxNodes : Nat)
    (prefixes : Array String) : IO Unit := do
  let mut queue : Array (Name × Nat) := roots.map (fun n => (n, 0))
  let mut scheduled : NameHashSet := {}
  for n in roots do
    scheduled := scheduled.insert n
  let mut idx := 0
  let mut depthLimited := false
  while idx < queue.size && idx < maxNodes do
    let (n, depth) := queue[idx]!
    idx := idx + 1
    let some info := env.find? n | throw (IO.userError s!"Missing constant: {n}")
    let types := info.type.getUsedConstants
    let body := info.value? (allowOpaque := true)
    let values := match body with
      | some e => e.getUsedConstants
      | none => #[]
    let recd := Json.mkObj [
      ("name", toJson n.toString), ("depth", toJson depth),
      ("kind", toJson (infoKind info)),
      ("has_value", toJson body.isSome),
      ("type_refs", toJson (types.map Name.toString)),
      ("value_refs", toJson (values.map Name.toString))]
    IO.println s!"GRHDEP1\t{recd.compress}"
    for dep in types ++ values do
      if allowed prefixes dep && !scheduled.contains dep then
        if depth < maxDepth then
          scheduled := scheduled.insert dep
          queue := queue.push (dep, depth + 1)
        else
          depthLimited := true
  let finish := Json.mkObj [
    ("visited", toJson idx),
    ("truncated", toJson (decide (idx < queue.size))),
    ("depth_limited", toJson depthLimited),
    ("queued", toJson queue.size)]
  IO.println s!"GRHDEPEND\t{finish.compress}"

end GRHCProbe
