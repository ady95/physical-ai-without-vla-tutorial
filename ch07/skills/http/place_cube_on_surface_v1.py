import math

def skill(robot, guard, obj, x, y, surface_z):
    def fail(msg):
        return {'ok': False, 'message': msg}

    goal = surface_z + 0.025
    if not (math.isfinite(x) and math.isfinite(y) and 0.025 <= goal <= 0.6):
        return fail('Invalid placement coordinates')
    ctx = {'s': robot.get_state(), 'calls': 1, 'error': 'Motion failed'}

    def move(a, b, z, yaw, flexible):
        tried = []
        heights = [z]
        while heights and len(tried) < 5 and ctx['calls'] <= 57:
            h = heights.pop(0)
            if not 0 <= h <= 0.6 or any(abs(h-k) < 0.001 for k in tried):
                continue
            tried.append(h)
            g = guard.check_move(a, b, h, yaw)
            ctx['calls'] += 1
            if g['ok']:
                r = robot.move_to(a, b, h, yaw)
                ctx['calls'] += 1
                ctx['s'] = r['state'] if 'state' in r else robot.get_state()
                if 'state' not in r:
                    ctx['calls'] += 1
                if r['ok']:
                    return True
                ctx['error'] = r['message']
                if not r.get('rejected_by_safety_guard'):
                    return False
            else:
                ctx['error'] = 'No safe path to waypoint'
            if flexible:
                info = g.get('info', {})
                for k in ('suggested_z', 'clearance_z'):
                    v = info.get(k)
                    if v is not None and v >= z-0.02:
                        heights.append(v)
                heights.extend([min(0.6, h+0.05), min(0.6, h+0.15)])
        return False

    def clearance():
        h = max(0.16, goal+0.10)
        for box in ctx['s']['obstacles'].values():
            h = max(h, box['center_m'][2]+box['size_m'][2]/2+0.12)
        return min(0.6, h)

    if ctx['s']['holding']:
        return fail('Gripper already occupied')
    for attempt in range(6):
        s = ctx['s']
        if obj not in s['objects'] or ctx['calls'] > 56:
            return fail('Cube unavailable or call limit reached')
        p = s['objects'][obj]
        yaw = (s['objects_yaw_deg'][obj]+45)%90-45
        if not move(p[0], p[1], min(0.6, max(clearance(), p[2]+0.10)), yaw, True):
            return fail(ctx['error'])
        q = ctx['s']['objects'].get(obj)
        if q is None or math.dist(p,q) > 0.005:
            continue
        if not move(q[0], q[1], q[2], yaw, False):
            return fail(ctx['error'])
        s = ctx['s']
        if obj not in s['objects'] or math.dist(s['tcp_position_m'], s['objects'][obj]) > 0.006:
            continue
        if ctx['calls'] >= 58:
            return fail('Call limit before grasp')
        r = robot.grasp()
        ctx['calls'] += 1
        ctx['s'] = r['state']
        if not ctx['s']['holding']:
            continue
        if not r['ok'] or obj not in ctx['s']['objects'] or math.dist(ctx['s']['objects'][obj], ctx['s']['tcp_position_m']) > 0.012:
            return fail('Uncertain grasp')
        a,b,c = ctx['s']['tcp_position_m']
        if not move(a,b,min(0.6,max(clearance(),c+0.10)),yaw,True):
            return fail(ctx['error'])
        if not ctx['s']['holding']:
            continue
        if not move(x,y,max(clearance(),ctx['s']['tcp_position_m'][2]),yaw,True):
            return fail(ctx['error'])
        if not ctx['s']['holding']:
            continue
        if not move(x,y,goal,yaw,False):
            return fail(ctx['error'])
        if not ctx['s']['holding']:
            continue
        if ctx['calls'] >= 60:
            return fail('Call limit before release')
        r = robot.release()
        s = r['state']
        p = s['objects'].get(obj)
        if r['ok'] and not s['holding'] and p is not None and math.hypot(p[0]-x,p[1]-y) <= 0.01 and abs(p[2]-goal) <= 0.004:
            return {'ok': True, 'message': 'Released cube at verified surface pose'}
        return fail('Release or final pose not verified')
    return fail('Cube moved or slipped repeatedly')