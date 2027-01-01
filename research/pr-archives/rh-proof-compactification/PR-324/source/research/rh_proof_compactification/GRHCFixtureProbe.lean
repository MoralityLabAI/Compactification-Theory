import Fixture
import Lean.Util.NumObjs

open Lean Elab Command

-- Exactly the type of the generated root, with no extra assumptions.
example : GRHCFixture.Spec := GRHCFixture.root

#print axioms GRHCFixture.root

run_cmd do
  let env ← getEnv
  let root := `GRHCFixture.root
  let moduleIdx := env.getModuleIdxFor? root
  unless moduleIdx.isSome do
    throwError "root not imported"
  let mut queue : Array Name := #[root]
  let mut seen : NameHashSet := {}
  let mut cursor := 0
  let mut rootNodes := 0
  let mut localNodes := 0
  let mut decls : Array Json := #[]
  while cursor < queue.size do
    let n := queue[cursor]!
    cursor := cursor + 1
    if seen.contains n then continue
    seen := seen.insert n
    let some info := env.find? n | throwError "missing local constant"
    let mut nodes := 0
    let mut refs := info.type.getUsedConstants
    if let some e := info.value? (allowOpaque := true) then
      nodes ← liftIO e.numObjs
      refs := refs ++ e.getUsedConstants
    if n == root then rootNodes := nodes
    localNodes := localNodes + nodes
    decls := decls.push (Json.mkObj [("name", toJson n.toString), ("body_objects", toJson nodes)])
    for dep in refs do
      if env.getModuleIdxFor? dep == moduleIdx && !seen.contains dep then
        queue := queue.push dep
  let result := Json.mkObj [
    ("root_body_objects", toJson rootNodes),
    ("local_closure_body_objects", toJson localNodes),
    ("local_declarations", toJson decls)]
  liftIO <| IO.println s!"GRHC_FIXTURE\t{result.compress}"
