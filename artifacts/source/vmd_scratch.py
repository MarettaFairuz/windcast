
import numpy as np


def vmd_batch(

    signals,
    K=4,
    alpha=2000.0,
    tau=0.0,
    DC=0,
    init=1,
    tol=1e-6,
    max_iter=500,
    window=48,
    mirror=True

):

    # ============================================
    # 1. Persiapan sinyal
    # ============================================

    f = np.asarray(
        signals,
        dtype=np.float64
    )

    assert f.ndim == 2

    assert f.shape[1] == window

    assert np.isfinite(f).all()

    assert window % 2 == 0

    assert K >= 2

    assert alpha > 0

    assert init == 1

    n, L = f.shape


    # ============================================
    # 2. Mirror extension
    # ============================================

    pad = L // 2 if mirror else 0

    if mirror:

        ext = np.concatenate(

            [

                f[:, :pad][:, ::-1],

                f,

                f[:, -pad:][:, ::-1]

            ],

            axis=1
        )

    else:

        ext = f


    # ============================================
    # 3. Transformasi domain frekuensi
    # ============================================

    T = ext.shape[1]

    freq = np.fft.rfftfreq(T)

    F = np.fft.rfft(
        ext,
        axis=1
    )


    # ============================================
    # 4. Inisialisasi mode dan frekuensi pusat
    # ============================================

    U = np.zeros(

        (n, K, len(freq)),

        dtype=np.complex128
    )

    omega = np.broadcast_to(

        np.arange(K) / (2 * K),

        (n, K)

    ).copy()

    dual = np.zeros_like(F)

    total = np.zeros_like(F)

    done = np.zeros(
        n, dtype=bool
    )

    iterations = np.zeros(
        n, dtype=np.int32
    )


    # ============================================
    # 5. Iterasi pembaruan VMD
    # ============================================

    for step in range(1, max_iter + 1):

        ix = np.flatnonzero(~done)

        if len(ix) == 0:
            break

        err = np.zeros(len(ix))


        for k in range(K):

            prev = U[ix, k, :].copy()

            rest = total[ix] - prev


            # Pembaruan mode

            new = (

                F[ix]
                - rest
                - dual[ix] / 2

            ) / (

                1 + alpha * (

                    freq[None, :]
                    - omega[ix, k, None]

                ) ** 2
            )


            U[ix, k, :] = new

            total[ix] = rest + new


            # Pembaruan frekuensi pusat

            power = np.abs(new) ** 2

            denom = power.sum(axis=1)

            center = np.divide(

                (power * freq).sum(axis=1),

                denom,

                out=omega[ix, k].copy(),

                where=denom > 0
            )


            if DC and k == 0:

                omega[ix, k] = 0

            else:

                omega[ix, k] = center


            # Perubahan mode

            err += (

                np.abs(new - prev) ** 2

            ).sum(axis=1) / T


        # Pembaruan Lagrange multiplier

        dual[ix] += tau * (

            total[ix] - F[ix]
        )


        iterations[ix] = step


        # Pemeriksaan konvergensi

        done[ix[err < tol]] = True


    # ============================================
    # 6. Pengurutan berdasarkan frekuensi pusat
    # ============================================

    order = np.argsort(

        omega,

        axis=1,

        kind="stable"
    )

    omega = np.take_along_axis(

        omega,

        order,

        axis=1
    )

    U = np.take_along_axis(

        U,

        order[:, :, None],

        axis=1
    )


    # ============================================
    # 7. Kembali ke domain waktu
    # ============================================

    modes = np.fft.irfft(

        U,

        n=T,

        axis=-1

    )[:, :, pad:pad + L]


    # ============================================
    # 8. Evaluasi energi residu
    # ============================================

    residue = (

        np.sum(

            (f - modes.sum(axis=1)) ** 2,

            axis=1

        )

        / np.maximum(

            np.sum(f ** 2, axis=1),

            1e-15
        )
    )


    assert np.isfinite(modes).all()

    assert np.isfinite(residue).all()


    return (

        modes,

        omega,

        residue,

        iterations,

        done
    )
