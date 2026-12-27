package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

class PlyMeshLoaderTest {

    @Test
    fun parsesBinaryLittleEndianMillimetreMeshPlyIntoMetresMeshData() {
        // Synthesize a 4-vertex, 2-triangle square plate in millimetres (40 x 40 mm at z = 10 mm)
        // with normals and RGB colors — matching EasyScanner's pc_build_poisson_mesh output.
        val header = (
            "ply\n" +
                "format binary_little_endian 1.0\n" +
                "comment EasyScanner Screened Poisson mesh (mm)\n" +
                "element vertex 4\n" +
                "property float x\nproperty float y\nproperty float z\n" +
                "property float nx\nproperty float ny\nproperty float nz\n" +
                "property uchar red\nproperty uchar green\nproperty uchar blue\n" +
                "element face 2\n" +
                "property list uchar int vertex_indices\n" +
                "end_header\n"
            ).toByteArray(Charsets.US_ASCII)

        val verts = arrayOf(
            floatArrayOf(0f, 0f, 10f),
            floatArrayOf(40f, 0f, 10f),
            floatArrayOf(40f, 40f, 10f),
            floatArrayOf(0f, 40f, 10f),
        )
        val vBuf = ByteBuffer.allocate(4 * 27).order(ByteOrder.LITTLE_ENDIAN)
        for (v in verts) {
            vBuf.putFloat(v[0]).putFloat(v[1]).putFloat(v[2])
            vBuf.putFloat(0f).putFloat(0f).putFloat(1f)
            vBuf.put(120.toByte()).put(200.toByte()).put(240.toByte())
        }
        val fBuf = ByteBuffer.allocate(2 * 13).order(ByteOrder.LITTLE_ENDIAN)
        fBuf.put(3.toByte()).putInt(0).putInt(1).putInt(2)
        fBuf.put(3.toByte()).putInt(0).putInt(2).putInt(3)

        val out = ByteArrayOutputStream()
        out.write(header)
        out.write(vBuf.array())
        out.write(fBuf.array())

        val mesh = PlyMeshLoader.parseBinaryPlyToMeshData(out.toByteArray())
        assertNotNull("Expected parsed MeshData", mesh)
        mesh!!
        assertEquals(4, mesh.vertexCount)
        assertEquals(2, mesh.triangleCount)
        // Millimetres must be converted to metres (40 mm -> 0.040 m, 10 mm -> 0.010 m).
        assertEquals(0.0f, mesh.boundsMin[0], 1e-5f)
        assertEquals(0.040f, mesh.boundsMax[0], 1e-5f)
        assertEquals(0.040f, mesh.boundsMax[1], 1e-5f)
        assertEquals(0.010f, mesh.boundsMin[2], 1e-5f)
        assertEquals(1.0f, mesh.normals[2], 1e-5f)
        assertEquals(120, mesh.colors[0].toInt() and 0xFF)
        assertEquals(1.0f, mesh.refinedWeight[0], 1e-5f)
        assertTrue(mesh.indices.contentEquals(intArrayOf(0, 1, 2, 0, 2, 3)))
    }

    @Test
    fun computesSmoothAreaNormalsWhenMeshPlyOmitsNormals() {
        val header = (
            "ply\n" +
                "format binary_little_endian 1.0\n" +
                "element vertex 3\n" +
                "property float x\nproperty float y\nproperty float z\n" +
                "element face 1\n" +
                "property list uchar int vertex_indices\n" +
                "end_header\n"
            ).toByteArray(Charsets.US_ASCII)
        val vBuf = ByteBuffer.allocate(3 * 12).order(ByteOrder.LITTLE_ENDIAN)
        vBuf.putFloat(0f).putFloat(0f).putFloat(0f)
        vBuf.putFloat(0.1f).putFloat(0f).putFloat(0f)
        vBuf.putFloat(0f).putFloat(0.1f).putFloat(0f)
        val fBuf = ByteBuffer.allocate(13).order(ByteOrder.LITTLE_ENDIAN)
        fBuf.put(3.toByte()).putInt(0).putInt(1).putInt(2)

        val out = ByteArrayOutputStream()
        out.write(header); out.write(vBuf.array()); out.write(fBuf.array())

        val mesh = PlyMeshLoader.parseBinaryPlyToMeshData(out.toByteArray())!!
        assertEquals(3, mesh.vertexCount)
        assertEquals(1, mesh.triangleCount)
        // Outward CCW normal of XY triangle must point +Z.
        assertEquals(0f, mesh.normals[0], 1e-4f)
        assertEquals(0f, mesh.normals[1], 1e-4f)
        assertEquals(1f, mesh.normals[2], 1e-4f)
    }

    @Test
    fun detectsTriangleMeshPlyVsPointCloudPlyFromHeaderOnly() {
        val meshFile = java.nio.file.Files.createTempFile("es_mesh_hdr", ".ply").toFile()
        val cloudFile = java.nio.file.Files.createTempFile("es_cloud_hdr", ".ply").toFile()
        try {
            meshFile.writeBytes(
                (
                    "ply\nformat binary_little_endian 1.0\n" +
                        "element vertex 100\nproperty float x\nproperty float y\nproperty float z\n" +
                        "element face 180\nproperty list uchar int vertex_indices\nend_header\n" +
                        "0123456789abcdef"
                    ).toByteArray(Charsets.US_ASCII),
            )
            cloudFile.writeBytes(
                (
                    "ply\nformat binary_little_endian 1.0\n" +
                        "element vertex 50000\nproperty float x\nproperty float y\nproperty float z\n" +
                        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" +
                        "0123456789abcdef"
                    ).toByteArray(Charsets.US_ASCII),
            )
            assertTrue(PlyMeshLoader.isTriangleMeshPly(meshFile))
            org.junit.Assert.assertFalse(PlyMeshLoader.isTriangleMeshPly(cloudFile))
        } finally {
            meshFile.delete()
            cloudFile.delete()
        }
    }
}
