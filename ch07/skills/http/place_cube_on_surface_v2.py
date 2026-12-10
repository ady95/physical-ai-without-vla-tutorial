import math

def skill(robot, guard, obj, x, y, surface_z):
    def fail(msg):
        return {'ok': False, 'message': msg}

    z = surface_z + 0.025
    if not (0.025 <= z <= 0.6 and math.isfinite(x) and math.isfinite(y)):
        return fail('Invalid destination')
    d = {'s': robot.get_state(), 'calls': 1, 'msg': 'No safe path'}

    def update(r):
        if r.get('state') is not None:
            d['s'] = r['state']
        else:
            d['calls'] += 1
            d['s'] = robot.get_state()
        d['msg'] = r.get('message', 'Command failed')

    def height():
        h = max(0.18, z + 0.10)
        for b in d['s']['obstacles'].values():
            h = max(h, b['center_m'][2] + b['size_m'][2] / 2 + 0.15)
        return min(0.6, h)

    def move(a, b, c, yaw, flexible, held):
        levels = [c]
        seen = []
        while levels and len(seen) < 7:
            h = levels.pop(0)
            if not 0 <= h <= 0.6 or round(h, 4) in seen:
                continue
            seen.append(round(h, 4))
            for attempt in range(3):
                if d['calls'] >= 57:
                    d['msg'] = 'Call budget exhausted'
                    return False
                d['calls'] += 1
                g = guard.check_move(a, b, h, yaw)
                if g['ok']:
                    d['calls'] += 1
                    r = robot.move_to(a, b, h, yaw)
                    update(r)
                    if d['s']['holding'] != held:
                        d['msg'] = 'Gripper state changed'
                        return False
                    p = d['s']['tcp_position_m']
                    if not r.get('rejected_by_safety_guard') and (r['ok'] or (math.hypot(p[0]-a, p[1]-b) <= 0.003 and abs(p[2]-h) <= 0.003)):
                        return True
                    if not r.get('rejected_by_safety_guard'):
                        continue
                else:
                    d['msg'] = g.get('suggestion') or 'Guard rejected waypoint'
                break
            if flexible:
                info = g.get('info', {})
                for v in [info.get('suggested_z'), info.get('clearance_z'), h+0.05, h+0.15, 0.55]:
                    if v is not None and v >= c-0.005:
                        levels.append(v)
        return False

    if d['s']['holding']:
        return fail('Gripper already occupied')
    for cycle in range(5):
        s = d['s']
        if obj not in s['objects']:
            return fail('Cube not visible')
        a, b, c = s['objects'][obj]
        yaw = (s['objects_yaw_deg'].get(obj, 0)+45) % 90-45
        if not move(a, b, max(c+0.10, height()), yaw, True, False):
            return fail(d['msg'])
        for descend in [False, True]:
            p = d['s']['objects'].get(obj)
            if p is None or math.dist(p, [a,b,c]) > 0.005:
                break
            if not descend:
                if not move(a,b,c,yaw,False,False):
                    return fail(d['msg'])
            else:
                if d['calls'] >= 58:
                    return fail('Call budget exhausted')
                d['calls'] += 1
                update(robot.grasp())
        if not d['s']['holding']:
            continue
        p = d['s']['tcp_position_m']
        if not move(p[0],p[1],height(),yaw,True,True):
            if not d['s']['holding']:
                continue
            return fail(d['msg'])
        if not move(x,y,max(height(),d['s']['tcp_position_m'][2]),yaw,True,True):
            if not d['s']['holding']:
                continue
            return fail(d['msg'])
        if not move(x,y,z,yaw,False,True):
            if not d['s']['holding']:
                continue
            return fail(d['msg'])
        if d['calls'] >= 59:
            return fail('Call budget exhausted')
        d['calls'] += 1
        r = robot.release()
        update(r)
        p = d['s']['objects'].get(obj)
        if r['ok'] and not d['s']['holding'] and p is not None and math.hypot(p[0]-x,p[1]-y) <= 0.012 and abs(p[2]-z) <= 0.004:
            return {'ok': True, 'message': 'Placement verified'}
        return fail('Release or final cube position not verified')
    return fail('Cube could not be retained after retries')