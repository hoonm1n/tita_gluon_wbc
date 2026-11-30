"""TRAINING_SIM / VALIDATION_SIM. Shared 50 Hz stop state and flat-ground wheel odometry."""



def joint_vector(xp, x, y, z):
    return xp.stack((x, y, z), -1)


def cross(xp, a, b):
    x, y, z = (a[..., i] for i in range(3))
    u, v, w = (b[..., i] for i in range(3))
    return joint_vector(xp, y*w-z*v, z*u-x*w, x*v-y*u)


def estimate_velocity(xp, q, dq, down, gyro, radius):
    """Body velocity from two no-slip spherical contact constraints.

    Inputs are left four then right four, radians, body gravity and gyro.
    The model is the corrected TITA XML's flat-ground wheel geometry.
    """
    estimates, heights = [], []
    for offset, side in ((0, 1), (4, -1)):
        hip, thigh, knee = (q[..., offset+i] for i in range(3))
        hip_rate, thigh_rate, knee_rate, wheel_rate = (dq[..., offset+i] for i in range(4))
        a = thigh+knee
        c, s = xp.cos(hip), xp.sin(hip)
        zero = c*0
        axis = joint_vector(xp, zero, c, s)
        hip_axis = joint_vector(xp, zero+1, zero, zero)
        leg_y = .1426*side
        wheel_y = .0514*side
        # Fixed transforms map the two knee-plane links into base x/-z at hip=0.
        x = -.2*(xp.sin(thigh)+xp.sin(a))
        z = -.2*(xp.cos(thigh)+xp.cos(a))
        theta_x = -.2*(xp.cos(thigh)*thigh_rate+xp.cos(a)*(thigh_rate+knee_rate))
        theta_z = .2*(xp.sin(thigh)*thigh_rate+xp.sin(a)*(thigh_rate+knee_rate))
        offset_vec = joint_vector(xp, x, (leg_y+wheel_y)*c-z*s,
                                  (leg_y+wheel_y)*s+z*c)
        center = offset_vec + joint_vector(xp, zero, zero+.0895*side, zero)
        center_dot = cross(xp, hip_axis*hip_rate[..., None], offset_vec)
        center_dot += joint_vector(xp, theta_x, -theta_z*s, theta_z*c)
        angular = gyro + hip_axis*hip_rate[..., None] + axis*(thigh_rate+knee_rate+wheel_rate)[..., None]
        contact = down * radius[..., None]
        estimates.append(-center_dot-cross(xp, gyro, center)-cross(xp, angular, contact))
        heights.append((center*down).sum(-1))
    difference = estimates[0]-estimates[1]
    confident = (xp.abs(heights[0]-heights[1]) < .035) & ((difference**2).sum(-1) < .25**2)
    return (estimates[0]+estimates[1])*.5, confident


class StopState:
    def __init__(self, xp, like):
        self.xp = xp
        self.reset(like)

    def reset(self, like, ids=None):
        for field in ('mode', 'dwell', 'distance', 'heading', 'x', 'y', 'yaw'):
            if ids is None:
                setattr(self, field, self.xp.zeros_like(like))
            else:
                getattr(self, field)[ids] = 0

    def advance(self, request, estimated, gyro, confidence, dt, xy, yaw, ids=slice(None)):
        xp = self.xp
        mode = self.mode[ids]
        active = dt + xp.zeros_like(mode) > 0
        stop = (xp.abs(request) <= 1e-6).all(-1)
        slow = confidence & ((estimated[..., :2]**2).sum(-1) < .10**2) & (xp.abs(gyro) < .15)
        stand = mode == 2
        dwell = xp.where(stop & slow, self.dwell[ids]+dt, 0.)
        acquire = stop & ~stand & (dwell >= .20-1e-6)
        holding = stop & stand
        self.mode[ids] = xp.where(active, xp.where(stop, xp.where(holding | acquire, 2., 1.), 0.), mode)
        self.dwell[ids] = xp.where(active, xp.minimum(dwell, xp.zeros_like(dwell)+.20), self.dwell[ids])
        self.distance[ids] = xp.where(active, xp.where(holding, self.distance[ids]
                                     + xp.where(confidence, estimated[..., 0]*dt, 0.), 0.), self.distance[ids])
        self.heading[ids] = xp.where(active, xp.where(holding, self.heading[ids]+gyro*dt, 0.), self.heading[ids])
        for name, value in (('x', xy[..., 0]), ('y', xy[..., 1]), ('yaw', yaw)):
            field = getattr(self, name)
            field[ids] = xp.where(active & acquire, value, field[ids])

    def channels(self):
        xp = self.xp
        near = self.distance.clip(-.30, .30)
        mode = xp.where(self.mode == 2, 1., xp.where(self.mode == 1, -1., 0.))
        # Scale matches the original 38-input policy's displacement and heading.
        return 5*near, 2*self.heading.clip(-.5, .5), mode, 5*(self.distance-near).clip(-.7, .7)
