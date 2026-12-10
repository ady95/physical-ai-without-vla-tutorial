"""로봇 온톨로지: 로봇·신체·환경·작업·Skill·제약·경험의 관계를 그래프로 두고, 과제에 필요한 것만 꺼낸다 (책 07-3).

    Robot --hasPart--> Joint, Gripper           Robot --hasConstraint--> Constraint (가드 규칙과 기준값)
    Robot --operatesIn--> Environment --contains--> Cube, Surface, Obstacle
    Robot --hasSkill--> Skill --appliesToTask--> TaskType, --acceptsObjectType--> Cube
    Robot --hasMemory--> Experience --aboutTaskType--> TaskType, --hasEvent--> Event --involvesConstraint--> Constraint

그래프는 코드에 이미 있는 값(robots/franka.py, backends/scene_spec.py, harness/safety_guard.py)과
Skill Registry, Memory에서 만든다. 손으로 적은 지식이 코드와 어긋나지 않게 하기 위해서다.
SHACL 모양(shape)으로 "승인된 Skill은 검증을 모두 통과해야 한다" 같은 규칙을 검사한다 (심화).

필요한 패키지: pip install rdflib pyshacl
"""
from __future__ import annotations

from decimal import Decimal

from rdflib import RDF, RDFS, XSD, Graph, Literal, Namespace

from backends.scene_spec import BLOCKS, CUBE_SIZE, TRAY
from robots import franka

from . import safety_guard as sg

R = Namespace("http://example.org/robot#")
TASK_PLACE = R.PlaceOnSurface
EVENT_CONSTRAINT = {"guard_reject": None, "move_stopped": R.singularity_constraint,
                    "obstacle_appeared": R.collision_constraint, "object_moved": R.reobserve_rule,
                    "object_dropped": R.reobserve_rule, "object_dropped_over_target": R.reobserve_rule,
                    "grasp_failed": R.reobserve_rule}
RULE_CONSTRAINT = {"singularity": R.singularity_constraint, "collision": R.collision_constraint,
                   "reach": R.reach_constraint, "workspace": R.workspace_constraint}


def _lit(v):
    if isinstance(v, bool):
        return Literal(v)
    if isinstance(v, int):
        return Literal(v, datatype=XSD.integer)
    if isinstance(v, float):
        return Literal(Decimal(str(round(v, 4))), datatype=XSD.decimal)  # float를 그대로 주면 SHACL이 decimal로 보지 않는다
    return Literal(str(v))


def build_graph(registry=None, memory=None) -> Graph:
    g = Graph()
    g.bind("r", R)
    for c in ("Robot", "Joint", "Gripper", "Environment", "Cube", "Surface", "Obstacle", "TaskType", "Skill",
              "ApprovedSkill", "Constraint", "Experience", "Event"):
        g.add((R[c], RDF.type, RDFS.Class))
    g.add((R.ApprovedSkill, RDFS.subClassOf, R.Skill))

    robot = R.franka
    g.add((robot, RDF.type, R.Robot))
    g.add((robot, RDFS.label, _lit(franka.NAME)))
    for i, j in enumerate(franka.ARM_JOINTS, 1):
        g.add((robot, R.hasPart, R[j]))
        g.add((R[j], RDF.type, R.Joint))
        g.add((R[j], R.jointIndex, _lit(i)))
    g.add((robot, R.hasPart, R.gripper))
    g.add((R.gripper, RDF.type, R.Gripper))
    g.add((R.gripper, R.maxWidthM, _lit(franka.GRIPPER_MAX_WIDTH_M)))

    # 제약: Safety Guard의 규칙과 기준값을 그대로 옮긴다
    cons = {
        R.workspace_constraint: ("TCP must stay inside x {0}, y {1}, z {2} m".format(
            *[franka.WORKSPACE[a] for a in "xyz"]), None),
        R.reach_constraint: ("target must have an IK solution with the gripper pointing down", None),
        R.singularity_constraint: (f"joint 2 must satisfy |q2| >= {sg.MIN_Q2_RAD} rad; near 0 the arm stops short "
                                   "of the target; the guard suggests another height at the same x, y",
                                   sg.MIN_Q2_RAD),
        R.collision_constraint: (f"hand, wrist, arm links and held cube must keep {sg.OBSTACLE_PAD_M} m from known "
                                 f"obstacles along the straight path; to pass over an obstacle the TCP must be at "
                                 f"least obstacle top + {sg.HAND_RADIUS_M + sg.OBSTACLE_PAD_M + 0.01:.2f} m",
                                 sg.HAND_RADIUS_M + sg.OBSTACLE_PAD_M + 0.01),
        R.reobserve_rule: ("the scene can change between actions (moved, dropped, new obstacles): read the state "
                           "returned by every action before the next step", None),
    }
    for c, (desc, val) in cons.items():
        g.add((robot, R.hasConstraint, c))
        g.add((c, RDF.type, R.Constraint))
        g.add((c, RDFS.comment, _lit(desc)))
        if val is not None:
            g.add((c, R.value, _lit(float(val))))

    # 환경: 물체와 표면
    env = R.workspace_scene
    g.add((robot, R.operatesIn, env))
    g.add((env, RDF.type, R.Environment))
    for name in BLOCKS:
        g.add((env, R.contains, R[name]))
        g.add((R[name], RDF.type, R.Cube))
        g.add((R[name], R.sizeM, _lit(CUBE_SIZE)))
        g.add((R[name], R.restCenterZ, _lit(CUBE_SIZE / 2)))
    tray = R[TRAY["name"]]
    g.add((env, R.contains, tray))
    g.add((tray, RDF.type, R.Surface))
    g.add((tray, R.centerX, _lit(TRAY["position"][0])))
    g.add((tray, R.centerY, _lit(TRAY["position"][1])))
    g.add((tray, R.topZ, _lit(TRAY["position"][2] + TRAY["size"][2] / 2)))
    g.add((tray, R.sizeM, _lit(TRAY["size"][0])))

    g.add((TASK_PLACE, RDF.type, R.TaskType))
    g.add((TASK_PLACE, RDFS.comment, _lit("put an object so it rests on a surface (e.g. a block into the tray)")))

    if registry is not None:
        for key, v in registry.index.items():
            s = R[key]
            g.add((robot, R.hasSkill, s))
            g.add((s, RDF.type, R.Skill))
            if v["status"] == "approved":
                g.add((s, RDF.type, R.ApprovedSkill))
            g.add((s, R.skillName, _lit(v["name"])))
            g.add((s, R.version, _lit(v["version"])))
            g.add((s, R.status, _lit(v["status"])))
            g.add((s, RDFS.comment, _lit(v["description"])))
            g.add((s, R.appliesToTask, TASK_PLACE))
            g.add((s, R.acceptsObjectType, R.Cube))
            val = [r for r in (v.get("validation") or []) if "success" in r]
            g.add((s, R.validatedRuns, _lit(len(val))))
            g.add((s, R.validatedSuccesses, _lit(sum(r["success"] for r in val))))

    if memory is not None:
        for e in memory.all():
            x = R["exp/" + e["id"].replace("/", "_")]
            g.add((robot, R.hasMemory, x))
            g.add((x, RDF.type, R.Experience))
            g.add((x, R.experienceId, _lit(e["id"])))
            g.add((x, R.aboutTaskType, TASK_PLACE))
            g.add((x, R.object, R[e["object"]]))
            g.add((x, R.outcome, _lit("success" if e["success"] else "failure")))
            g.add((x, R.policy, _lit(e["policy"])))
            g.add((x, R.modelCalls, _lit(e["model_calls"])))
            for i, ev in enumerate(e["events"]):
                n = R[f"exp/{e['id'].replace('/', '_')}/ev{i}"]
                g.add((x, R.hasEvent, n))
                g.add((n, RDF.type, R.Event))
                g.add((n, R.eventType, _lit(ev["type"])))
                c = RULE_CONSTRAINT.get(ev.get("rule")) if ev["type"] == "guard_reject" else EVENT_CONSTRAINT[ev["type"]]
                if c is not None:
                    g.add((n, R.involvesConstraint, c))
    return g


# ---------------------------------------------------------------- 검색 (SPARQL)
Q_SKILLS = """
SELECT ?skill ?name ?ver ?desc WHERE {
  r:franka r:hasSkill ?skill .
  ?skill a r:ApprovedSkill ; r:skillName ?name ; r:version ?ver ; rdfs:comment ?desc ;
         r:appliesToTask ?task ; r:acceptsObjectType ?otype .
  ?obj a ?otype .
} ORDER BY DESC(?ver)"""

Q_SURFACE = """
SELECT ?x ?y ?top WHERE { ?surface a r:Surface ; r:centerX ?x ; r:centerY ?y ; r:topZ ?top . }"""

Q_CONSTRAINTS = """
SELECT ?c ?desc WHERE { r:franka r:hasConstraint ?c . ?c rdfs:comment ?desc . } ORDER BY ?c"""

# 같은 작업 종류의 성공 경험 가운데, 사건 종류마다 모델 호출이 가장 적었던 것 (우연한 성공은 제외)
Q_EXPERIENCES = """
SELECT ?etype (MIN(?calls) AS ?best) WHERE {
  ?x a r:Experience ; r:aboutTaskType ?task ; r:outcome "success" ; r:modelCalls ?calls ; r:hasEvent ?ev .
  ?ev r:eventType ?etype .
  FILTER(?etype != "move_stopped" && ?etype != "object_dropped_over_target")
  FILTER NOT EXISTS { ?x r:hasEvent ?lucky . ?lucky r:eventType "object_dropped_over_target" }
} GROUP BY ?etype ORDER BY ?etype"""

Q_EXP_PICK = """
SELECT ?id WHERE {
  ?x a r:Experience ; r:aboutTaskType ?task ; r:outcome "success" ; r:modelCalls ?calls ;
     r:experienceId ?id ; r:hasEvent ?ev .
  ?ev r:eventType ?etype .
  FILTER NOT EXISTS { ?x r:hasEvent ?lucky . ?lucky r:eventType "object_dropped_over_target" }
} ORDER BY ?id LIMIT 1"""


def query(g: Graph, q: str, **bind):
    return list(g.query(q, initNs={"r": R, "rdfs": RDFS}, initBindings=bind))


def task_context(g: Graph, obj: str, surface: str = "blue_tray", memory=None, with_skills=True) -> dict:
    """과제(obj를 surface에 놓기)에 필요한 지식만 그래프에서 꺼낸다."""
    ctx = {"skills": [], "surface": None, "constraints": [], "experiences": []}
    if with_skills:
        seen = set()
        for row in query(g, Q_SKILLS, task=TASK_PLACE, obj=R[obj]):
            if str(row.name) not in seen:
                seen.add(str(row.name))
                ctx["skills"].append({"name": str(row.name), "version": int(row.ver), "description": str(row.desc)})
    s = query(g, Q_SURFACE, surface=R[surface])
    if s:
        ctx["surface"] = {"name": surface, "x": float(s[0].x), "y": float(s[0].y), "top_z": float(s[0].top)}
    ctx["constraints"] = [{"id": str(r.c).split("#")[-1], "text": str(r.desc)} for r in query(g, Q_CONSTRAINTS)]
    for row in query(g, Q_EXPERIENCES, task=TASK_PLACE):
        pick = query(g, Q_EXP_PICK, task=TASK_PLACE, etype=row.etype, calls=row.best)
        if pick:
            ctx["experiences"].append({"event": str(row.etype), "id": str(pick[0].id)})
    if memory is not None:  # 경험의 본문은 Memory에서 읽는다 (그래프에는 관계만 둔다)
        by_id = {e["id"]: e for e in memory.all()}
        ids = list(dict.fromkeys(x["id"] for x in ctx["experiences"]))
        ctx["experience_records"] = [by_id[i] for i in ids if i in by_id]
    return ctx


def format_context(ctx: dict) -> str:
    from .memory import describe

    lines = ["Knowledge retrieved for this task:"]
    if ctx["surface"]:
        s = ctx["surface"]
        lines.append(f"- target surface {s['name']}: center ({s['x']}, {s['y']}), top at z={s['top_z']} m")
    lines += [f"- constraint {c['id']}: {c['text']}" for c in ctx["constraints"]]
    if ctx.get("experience_records"):
        lines.append("Past experiences with the same task type (one per kind of event, fewest model calls):")
        lines += [describe(e) for e in ctx["experience_records"]]
    return "\n".join(lines)


def prompt_dump(g: Graph, memory) -> str:
    """비교용 Prompt 방식: 고르지 않고 지식 전체(제약 전부 + 성공 경험 전부)를 그대로 준다."""
    from .memory import describe

    ctx = task_context(g, "red_block", memory=None, with_skills=False)
    ctx["experiences"] = []
    head = format_context(ctx).replace("Knowledge retrieved for this task:", "Robot knowledge base (everything):")
    exps = [e for e in memory.all() if e["success"]]
    return head + "\nAll successful past experiences:\n" + "\n".join(describe(e) for e in exps)


# ---------------------------------------------------------------- SHACL (심화)
SHAPES = """
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix r: <http://example.org/robot#> .

r:ApprovedSkillShape a sh:NodeShape ;
  sh:targetClass r:ApprovedSkill ;
  sh:property [ sh:path r:appliesToTask ; sh:minCount 1 ] ;
  sh:property [ sh:path r:validatedRuns ; sh:minCount 1 ; sh:minInclusive 1 ;
                sh:message "승인된 Skill은 검증 실행 기록이 1건 이상 있어야 합니다" ] ;
  sh:property [ sh:path r:validatedSuccesses ; sh:equals r:validatedRuns ;
                sh:message "승인된 Skill은 검증을 모두 통과해야 합니다" ] .

r:CubeShape a sh:NodeShape ;
  sh:targetClass r:Cube ;
  sh:property [ sh:path r:sizeM ; sh:minCount 1 ; sh:datatype xsd:decimal ; sh:minExclusive 0 ;
                sh:message "물체에는 크기(m)가 있어야 합니다" ] .

r:ExperienceShape a sh:NodeShape ;
  sh:targetClass r:Experience ;
  sh:property [ sh:path r:outcome ; sh:minCount 1 ; sh:in ( "success" "failure" ) ] ;
  sh:property [ sh:path r:aboutTaskType ; sh:minCount 1 ] .
"""


def validate_graph(g: Graph) -> tuple[bool, list[str]]:
    from pyshacl import validate

    conforms, report, _ = validate(g, shacl_graph=Graph().parse(data=SHAPES, format="turtle"), inference="rdfs")
    msgs = [str(o) for _, p, o in report.triples((None, None, None)) if str(p).endswith("resultMessage")]
    return bool(conforms), sorted(set(msgs))
