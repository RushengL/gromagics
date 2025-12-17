import os
from pathlib import Path
from typing import Dict, Any, Optional, List, Union, Literal
# from .python_plot import safe_execute_plot_code
import uuid
from fastmcp import FastMCP, Context
from pymatgen.core import Structure
from pymatgen.io.vasp import Kpoints
from ase.dft.kpoints import BandPath
import yaml
import math
import numpy as np
import pickle
import subprocess

from .gromacs_calculate import energy_minimization,check_status, cancel_slurm_job

from pydantic import BaseModel, Field
from .sqlite_database import GromacsCalculationDB
import urllib3
from bs4 import BeautifulSoup

def main(config_path: str = None, port: int = 8933, host: str = "0.0.0.0"):
    # 加载配置文件
    if config_path is None:
        current_dir = Path(__file__).parent
        project_root = current_dir.parent.parent.parent.parent
        config_path = f"{project_root}/configs/mcp_config.yaml"

    with open(config_path, "r") as f:
        settings = yaml.safe_load(f)

    db_path = settings['db_path']
    attachment_path = settings['attachment_path']
    mp_api_key = settings['mp_api_key']
    structure_path = settings['structure_path']

    # 初始化SQLite数据库
    db = GromacsCalculationDB(db_path=db_path)

    mcp = FastMCP("GROMACS Agent", port=port, host=host, stateless_http=True)

    def write_record(calculation_id: str, data: dict):
        """写入计算记录到SQLite数据库"""
        db.write_record(calculation_id, data)
        return

    def read_record(calculation_id: str):
        """从SQLite数据库读取计算记录"""
        return db.read_record(calculation_id)

    def extract_calculation_data(calculation_ids: List[str]) -> Dict[str, Any]:
        """从计算记录中提取数据"""
        data = {}
        for calc_id in calculation_ids:
            record = read_record(calc_id)
            if record is not None:
                data[calc_id] = record
            else:
                data[calc_id] = None
        return data

    def extract_llm_friendly_result(data: Dict[str, Any]) -> Dict[str, Any]:
        """
        从GROMACS计算数据中提取LLM友好的结果摘要

        Args:
            data: GROMACS计算数据字典

        Returns:
            LLM友好的结果摘要字典
        """
        llm_friendly_result = {
            "status": data.get("status", "unknown"),
            "error": data.get("error"),
            "slurm_id": data.get("slurm_id"),
            "calculate_path": data.get("calculate_path"),
            "calc_type": data.get("calc_type"),
        }

        calc_type = data.get("calc_type")

        if calc_type == "energy_minimization":
            llm_friendly_result.update({
                "total_energy": data.get("total_energy"),
                "potential_energy": data.get("potential_energy"),
                "max_force": data.get("max_force"),  # 最大力
                "n_steps": data.get("n_steps"),
                "success": data.get("success")
            })

        elif calc_type == "md":
            llm_friendly_result.update({
                "total_energy": data.get("total_energy"),
                "potential_energy": data.get("potential_energy"),
                "kinetic_energy": data.get("kinetic_energy"),
                "temperature": data.get("temperature"),
                "pressure": data.get("pressure"),
                "simulation_time": data.get("simulation_time"),
                "time_step": data.get("time_step"),
                "n_steps": data.get("n_steps"),
                "ensemble": data.get("ensemble"),
                "thermostat": data.get("thermostat"),
                "barostat": data.get("barostat")
            })

        elif calc_type == "npt":
            llm_friendly_result.update({
                "total_energy": data.get("total_energy"),
                "temperature": data.get("temperature"),
                "pressure": data.get("pressure"),
                "density": data.get("density"),
                "box_volume": data.get("box_volume"),
                "simulation_time": data.get("simulation_time"),
                "ensemble": data.get("ensemble")
            })

        elif calc_type == "nvt":
            llm_friendly_result.update({
                "total_energy": data.get("total_energy"),
                "temperature": data.get("temperature"),
                "simulation_time": data.get("simulation_time"),
                "ensemble": data.get("ensemble"),
                "energy_drift": data.get("energy_drift")  # 能量漂移
            })

        elif calc_type == "free_energy":
            llm_friendly_result.update({
                "free_energy": data.get("free_energy"),
                "dg": data.get("dg"),  # 自由能变化
                "dh": data.get("dh"),  # 焓变
                "ds": data.get("ds"),  # 熵变
                "lambda_values": data.get("lambda_values"),
                "success": data.get("success")
            })

        elif calc_type == "analysis":
            llm_friendly_result.update({
                "rmsd": data.get("rmsd"),
                "rmsf": data.get("rmsf"),
                "rg": data.get("rg"),  # 回转半径
                "hbond_count": data.get("hbond_count"),
                "diffusion_coefficient": data.get("diffusion_coefficient"),
                "density": data.get("density")
            })

        # 添加通用的系统信息
        system_info = {
            "n_atoms": data.get("n_atoms"),
            "n_molecules": data.get("n_molecules"),
            "box_size": data.get("box_vectors"),
            "simulation_time_completed": data.get("simulation_time")
        }
        llm_friendly_result.update({k: v for k, v in system_info.items() if v is not None})

        # 添加能量收敛信息（如果可用）
        energy_convergence = data.get("energy_convergence")
        if energy_convergence:
            llm_friendly_result["energy_converged"] = energy_convergence.get("converged")
            llm_friendly_result["final_energy_drift"] = energy_convergence.get("final_drift")

        return llm_friendly_result

    # @mcp.tool(name="energy_minimization")
    # async def energy_minimization_tool(work_path: str, mdp_tags: Optional[Dict] = None,
    #                                kpoint_num: Optional[tuple[int, int, int]] = None,
    #                                potcar_map: Optional[Dict] = None) -> Dict[str, Any]:
    #     """
    #     Submit a GROMACS structural energy minimization job.
    #
    #     Args:
    #         structure_path: Path to the structure file (supports CIF, POSCAR, etc.).
    #         incar_tags: Additional INCAR parameters to merge with defaults. Use None unless explicitly specified by the user.
    #         kpoint_num: K-point mesh as a tuple (nx, ny, nz). If not provided, an automatic density of 40 is used.
    #         potcar_map: POTCAR mapping as {element: potcar}, e.g., {"Bi": "Bi_d", "Se": "Se"}. Use None unless explicitly specified by the user.
    #     Returns:
    #         A dict containing the submission result with keys:
    #         - calculation_id: Unique calculation identifier
    #         - slurm_id: SLURM job ID
    #         - success: Whether submission succeeded
    #         - error: Error message, if any
    #         - status: Job status ("pending"/"failed")
    #     """
    #     # 转换输入参数
    #
    #     # 生成随机UUID
    #     calculation_id = str(uuid.uuid4())
    #     struct = Structure.from_file(structure_path)
    #     mdp = {}
    #     mdp.update(settings['GROMAS_default_MDP']['relaxation'])
    #     if mdp_tags is not None:
    #         mdp.update(mdp_tags)
    #
    #     # 执行计算
    #     result = energy_minimization(
    #         calculation_id=calculation_id,
    #         work_dir=settings['work_dir'],
    #         struct=struct,
    #         incar_dict=,
    #         attachment_path=attachment_path,
    #     )
    #
    #     # 保存记录
    #     result['calculation_id'] = calculation_id
    #     write_record(calculation_id, result)
    #
    #     llm_friendly_result = {
    #         'calculation_id': calculation_id,
    #         'slurm_id': result['slurm_id'],
    #         'success': result['success'],
    #         'error': result['error'],
    #         'status': result['status'],
    #         'calculate_path': result['calculate_path']
    #     }
    #     return llm_friendly_result

    @mcp.tool(name="check_calculation_status")
    async def check_calculation_status_tool(calculation_ids: List[str]) -> Dict[str, Any]:
        """
        Check the status of calculation jobs and return results.

        Args:
            calculation_ids: List of calculation IDs to check

        Returns:
            A dict mapping each calculation_id to the following structure:
            {
                calculation_id: {
                    "slurm_id": "12345",
                    "calc_type": "relaxation",
                    "calculate_path": "/path/to/calculation",
                    "status": "running/completed/failed/error",
                    ... other result fields
                }
            }
        """
        # 从记录中获取计算信息
        calc_dict = {}
        llm_friendly_result = {}

        # 收集有效的计算记录
        for calc_id in calculation_ids:
            record = read_record(calc_id)
            if record is not None:
                calc_dict[calc_id] = record

        # 对有记录的计算检查SLURM状态
        if calc_dict:
            updated_results = check_status(calc_dict)
            # 更新记录
            for calc_id, result in updated_results.items():
                write_record(calc_id, result)
                calc_dict[calc_id] = result

        # 为所有计算ID构建返回结果
        for calc_id in calculation_ids:
            if calc_id in calc_dict:
                data = calc_dict[calc_id]
                llm_friendly_result[calc_id] = extract_llm_friendly_result(data)
            else:
                llm_friendly_result[calc_id] = {
                    "error": f"Calculation record {calc_id} not found",
                    "status": "error"
                }

        return llm_friendly_result

    @mcp.tool(name="list_calculations")
    async def list_calculations_tool(calc_type: Optional[str] = None, status: Optional[str] = None,
                                     limit: Optional[int] = 50) -> Dict[str, Any]:
        """
        List calculation records.

        Args:
            calc_type: Filter by calculation type ("relaxation", "scf", "nscf")
            status: Filter by status ("pending", "running", "completed", "failed", "error")
            limit: Maximum number of records to return, default 50

        Returns:
            result_dict: A dict containing the list of records
        """
        try:
            calculations = db.list_calculations(calc_type=calc_type, status=status, limit=limit)
            return {
                "success": True,
                "calculations": calculations,
                "total_count": len(calculations)
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "calculations": []
            }

    @mcp.tool(name="get_database_statistics")
    async def get_database_statistics_tool() -> Dict[str, Any]:
        """
        Get database statistics.

        Returns:
            Database statistics including total records, distribution by type and status, etc.
        """
        try:
            stats = db.get_statistics()
            return {
                "success": True,
                "statistics": stats
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "statistics": {}
            }

    @mcp.tool(name="delete_calculation")
    async def delete_calculation_tool(calculation_id: str) -> Dict[str, Any]:
        """
        Delete a calculation record.

        Args:
            calculation_id: ID of the record to delete

        Returns:
            Result of the deletion operation
        """
        try:
            success = db.delete_record(calculation_id)
            if success:
                return {
                    "success": True,
                    "message": f"成功删除计算记录 {calculation_id}"
                }
            else:
                return {
                    "success": False,
                    "error": f"计算记录 {calculation_id} 不存在"
                }
        except Exception as e:
            return {
                "success": False,
                "error": f"删除计算记录时出错: {str(e)}"
            }

    @mcp.tool(name="check_files_exist")
    async def check_files_exist(file_paths: list[str]) -> Dict[str, Any]:
        """
        Check whether each file in the list exists.

        Args:
            file_paths: List of file paths to check

        Returns:
            exist_dict: A dict of path -> bool, e.g.,
            {
                "file_path1": True,
                "file_path2": True,
                ......
            }
        """

        files_exist = {}
        for path in file_paths:
            files_exist[path] = os.path.exists(path)
        return files_exist

    @mcp.tool(name="read_calc_results_from_db")
    async def read_calc_results_from_db(calc_ids: list[str]) -> Dict[str, Any]:
        """
        Read calculation records.
        Args:
            calc_ids: List of calculation IDs to read

        Returns:
            A dict mapping each calculation_id to the following structure:
            {
                calculation_id: {
                    "slurm_id": "12345",
                    "calc_type": "relaxation",
                    "calculate_path": "/path/to/calculation",
                    "status": "running/completed/failed/error",
                    ... other result fields
                }
            }
        """
        llm_friendly_results = {}
        for calc_id in calc_ids:
            data = read_record(calc_id)
            if data is not None:
                llm_friendly_results[calc_id] = extract_llm_friendly_result(data)
            else:
                llm_friendly_results[calc_id] = {"error": "calc_id not found!"}
        return llm_friendly_results

    @mcp.tool(name="cancel_slurm_job")
    async def cancel_slurm_job_tool(calc_ids: list[str]) -> Dict[str, Any]:
        """
        Cancel SLURM jobs.

        Args:
            calc_ids: List of calculation IDs to cancel

        Returns:
            Result of the cancellation operations
        """
        result_dict = {}
        for calc_id in calc_ids:
            try:
                data = read_record(calc_id)
                if data is not None:
                    if data.get("status") == "running":
                        result = cancel_slurm_job(data.get("slurm_id"))
                        data["status"] = "cancelled"
                        write_record(calc_id, data)
                        result_dict[calc_id] = result
                    else:
                        result_dict[calc_id] = {"success": True,
                                                "message": f"SLURM job {data.get('slurm_id')} is not running"}
            except Exception as e:
                result_dict[calc_id] = {"success": False, "error": str(e)}

        return result_dict

    # 读取文件工具
    @mcp.tool(name="read_file")
    async def read_file(
            file_path: str,
            encoding: str = "utf-8",
            max_size_mb: int = 10
    ) -> str:
        """读取文件内容

        Args:
            file_path: 要读取的文件路径
            encoding: 文件编码，默认为utf-8
            max_size_mb: 最大文件大小限制（MB），默认为10MB

        Returns:
            文件内容或错误信息
        """
        try:
            # 检查文件是否存在
            if not os.path.exists(file_path):
                return f"错误：文件不存在 - {file_path}"

            # 检查文件大小
            file_size = os.path.getsize(file_path)
            max_size_bytes = max_size_mb * 1024 * 1024

            if file_size > max_size_bytes:
                return f"错误：文件过大 ({file_size / 1024 / 1024:.2f}MB)，超过限制 {max_size_mb}MB"

            # 读取文件
            with open(file_path, 'r', encoding=encoding) as file:
                content = file.read()

            # 返回文件信息
            file_info = f"文件: {file_path}\n大小: {file_size} 字节\n编码: {encoding}\n\n内容:\n{content}"
            return file_info

        except UnicodeDecodeError:
            return f"错误：无法使用 {encoding} 编码读取文件，请尝试其他编码"
        except PermissionError:
            return f"错误：没有读取文件的权限 - {file_path}"
        except Exception as e:
            return f"读取文件时出错：{str(e)}"

    # 写入文件工具
    @mcp.tool(name="write_file")
    async def write_file(
            file_path: str,
            content: str,
            encoding: str = "utf-8",
            mode: str = "w"
    ) -> str:
        """写入内容到文件

        Args:
            file_path: 要写入的文件路径
            content: 要写入的内容
            encoding: 文件编码，默认为utf-8
            mode: 写入模式，'w'为覆盖写入，'a'为追加写入

        Returns:
            写入结果信息
        """
        try:
            # 检查写入模式是否有效
            if mode not in ['w', 'a']:
                return "错误：写入模式必须是 'w'（覆盖）或 'a'（追加）"

            # 创建目录（如果不存在）
            directory = os.path.dirname(file_path)
            if directory and not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True)

            # 写入文件
            with open(file_path, mode, encoding=encoding) as file:
                file.write(content)

            # 验证文件是否写入成功
            if os.path.exists(file_path):
                file_size = os.path.getsize(file_path)
                action = "覆盖写入" if mode == "w" else "追加写入"
                return f"成功：文件已{action} - {file_path}\n文件大小: {file_size} 字节"
            else:
                return "错误：文件写入失败"

        except PermissionError:
            return f"错误：没有写入文件的权限 - {file_path}"
        except Exception as e:
            return f"写入文件时出错：{str(e)}"

    # 列出目录内容工具
    @mcp.tool("list_directory")
    async def list_directory(
            directory_path: str = ".",
            show_hidden: bool = False
    ) -> str:
        """列出目录中的文件和文件夹

        Args:
            directory_path: 目录路径，默认为当前目录
            show_hidden: 是否显示隐藏文件，默认为False

        Returns:
            目录内容列表
        """
        try:
            if not os.path.exists(directory_path):
                return f"错误：目录不存在 - {directory_path}"

            if not os.path.isdir(directory_path):
                return f"错误：路径不是目录 - {directory_path}"

            items = os.listdir(directory_path)

            # 过滤隐藏文件（以点开头）
            if not show_hidden:
                items = [item for item in items if not item.startswith('.')]

            if not items:
                return f"目录为空: {directory_path}"

            # 分类显示文件和文件夹
            files = []
            directories = []

            for item in items:
                item_path = os.path.join(directory_path, item)
                if os.path.isdir(item_path):
                    directories.append(f"[目录] {item}/")
                else:
                    size = os.path.getsize(item_path)
                    files.append(f"[文件] {item} ({size} 字节)")

            result = [f"目录内容: {directory_path}"]
            if directories:
                result.append("\n目录:")
                result.extend(directories)
            if files:
                result.append("\n文件:")
                result.extend(files)

            return "\n".join(result)

        except PermissionError:
            return f"错误：没有访问目录的权限 - {directory_path}"
        except Exception as e:
            return f"列出目录时出错：{str(e)}"

    # 文件信息工具
    @mcp.tool("get_file_info")
    async def get_file_info(file_path: str) -> str:
        """获取文件的详细信息

        Args:
            file_path: 文件路径

        Returns:
            文件的详细信息
        """
        try:
            if not os.path.exists(file_path):
                return f"错误：文件不存在 - {file_path}"

            stat_info = os.stat(file_path)

            info = [
                f"文件: {file_path}",
                f"大小: {stat_info.st_size} 字节",
                f"创建时间: {stat_info.st_ctime}",
                f"修改时间: {stat_info.st_mtime}",
                f"访问时间: {stat_info.st_atime}",
                f"权限: {oct(stat_info.st_mode)[-3:]}",
            ]

            if os.path.isdir(file_path):
                info.append("类型: 目录")
            else:
                info.append("类型: 文件")
                # 尝试检测文件类型
                import mimetypes
                mime_type, _ = mimetypes.guess_type(file_path)
                if mime_type:
                    info.append(f"MIME类型: {mime_type}")

            return "\n".join(info)

        except Exception as e:
            return f"获取文件信息时出错：{str(e)}"

    # 复制文件工具
    @mcp.tool(name="copy_file")
    async def copy_file(
            source_path: str,
            destination_path: str,
            overwrite: bool = False
    ) -> str:
        """复制文件到指定位置

        Args:
            source_path: 源文件路径
            destination_path: 目标文件路径
            overwrite: 是否覆盖已存在的文件，默认为False

        Returns:
            复制操作结果信息
        """
        try:
            # 检查源文件是否存在
            if not os.path.exists(source_path):
                return f"错误：源文件不存在 - {source_path}"

            if os.path.isdir(source_path):
                return f"错误：源路径是目录，请使用copy_directory工具 - {source_path}"

            # 检查目标文件是否已存在
            if os.path.exists(destination_path) and not overwrite:
                return f"错误：目标文件已存在 - {destination_path}，设置overwrite=True来覆盖"

            # 创建目标目录（如果不存在）
            destination_dir = os.path.dirname(destination_path)
            if destination_dir and not os.path.exists(destination_dir):
                os.makedirs(destination_dir, exist_ok=True)

            # 执行复制
            import shutil
            shutil.copy2(source_path, destination_path)

            # 验证复制结果
            if os.path.exists(destination_path):
                source_size = os.path.getsize(source_path)
                dest_size = os.path.getsize(destination_path)
                action = "覆盖" if overwrite else "复制"
                return f"成功：文件已{action}\n源: {source_path} ({source_size} 字节)\n目标: {destination_path} ({dest_size} 字节)"
            else:
                return "错误：文件复制失败"

        except PermissionError:
            return f"错误：没有文件操作权限 - {source_path} 或 {destination_path}"
        except Exception as e:
            return f"复制文件时出错：{str(e)}"

    # 复制目录工具
    @mcp.tool(name="copy_directory")
    async def copy_directory(
            source_path: str,
            destination_path: str,
            overwrite: bool = False
    ) -> str:
        """复制整个目录到指定位置

        Args:
            source_path: 源目录路径
            destination_path: 目标目录路径
            overwrite: 是否覆盖已存在的目录，默认为False

        Returns:
            复制操作结果信息
        """
        try:
            # 检查源目录是否存在
            if not os.path.exists(source_path):
                return f"错误：源目录不存在 - {source_path}"

            if not os.path.isdir(source_path):
                return f"错误：源路径不是目录 - {source_path}"

            # 检查目标目录是否已存在
            if os.path.exists(destination_path) and not overwrite:
                return f"错误：目标目录已存在 - {destination_path}，设置overwrite=True来覆盖"

            # 执行目录复制
            import shutil
            if os.path.exists(destination_path) and overwrite:
                shutil.rmtree(destination_path)

            shutil.copytree(source_path, destination_path)

            # 统计复制结果
            source_files = sum([len(files) for _, _, files in os.walk(source_path)])
            dest_files = sum([len(files) for _, _, files in os.walk(destination_path)])

            action = "覆盖" if overwrite else "复制"
            return f"成功：目录已{action}\n源: {source_path} ({source_files} 个文件)\n目标: {destination_path} ({dest_files} 个文件)"

        except PermissionError:
            return f"错误：没有目录操作权限 - {source_path} 或 {destination_path}"
        except Exception as e:
            return f"复制目录时出错：{str(e)}"

    # 移动文件/目录工具
    @mcp.tool(name="move_path")
    async def move_path(
            source_path: str,
            destination_path: str,
            overwrite: bool = False
    ) -> str:
        """移动文件或目录到指定位置

        Args:
            source_path: 源路径
            destination_path: 目标路径
            overwrite: 是否覆盖已存在的目标，默认为False

        Returns:
            移动操作结果信息
        """
        try:
            # 检查源路径是否存在
            if not os.path.exists(source_path):
                return f"错误：源路径不存在 - {source_path}"

            # 检查目标路径是否已存在
            if os.path.exists(destination_path) and not overwrite:
                return f"错误：目标路径已存在 - {destination_path}，设置overwrite=True来覆盖"

            # 如果目标存在且允许覆盖，先删除目标
            if os.path.exists(destination_path) and overwrite:
                if os.path.isdir(destination_path):
                    import shutil
                    shutil.rmtree(destination_path)
                else:
                    os.remove(destination_path)

            # 执行移动
            import shutil
            shutil.move(source_path, destination_path)

            # 验证移动结果
            if not os.path.exists(source_path) and os.path.exists(destination_path):
                item_type = "目录" if os.path.isdir(destination_path) else "文件"
                return f"成功：{item_type}已移动\n源: {source_path}\n目标: {destination_path}"
            else:
                return "错误：移动操作可能未完成"

        except PermissionError:
            return f"错误：没有路径操作权限 - {source_path} 或 {destination_path}"
        except Exception as e:
            return f"移动路径时出错：{str(e)}"

    # 删除文件工具
    @mcp.tool(name="delete_file")
    async def delete_file(
            file_path: str,
            confirm: bool = True
    ) -> str:
        """删除文件

        Args:
            file_path: 要删除的文件路径
            confirm: 是否需要确认，默认为True（在实际使用中可能需要前端确认）

        Returns:
            删除操作结果信息
        """
        try:
            # 检查文件是否存在
            if not os.path.exists(file_path):
                return f"错误：文件不存在 - {file_path}"

            if os.path.isdir(file_path):
                return f"错误：路径是目录，请使用delete_directory工具 - {file_path}"

            # 获取文件信息（用于确认）
            file_size = os.path.getsize(file_path)
            file_info = f"文件: {file_path}\n大小: {file_size} 字节"

            # 在实际应用中，这里应该有一个确认机制
            # 这里我们假设确认通过，直接删除
            if confirm:
                os.remove(file_path)

                # 验证删除结果
                if not os.path.exists(file_path):
                    return f"成功：文件已删除\n{file_info}"
                else:
                    return "错误：文件删除失败"
            else:
                return f"需要确认删除：\n{file_info}"

        except PermissionError:
            return f"错误：没有删除文件的权限 - {file_path}"
        except Exception as e:
            return f"删除文件时出错：{str(e)}"

    # 删除目录工具
    @mcp.tool(name="delete_directory")
    async def delete_directory(
            directory_path: str,
            recursive: bool = False,
            confirm: bool = True
    ) -> str:
        """删除目录

        Args:
            directory_path: 要删除的目录路径
            recursive: 是否递归删除非空目录，默认为False
            confirm: 是否需要确认，默认为True

        Returns:
            删除操作结果信息
        """
        try:
            # 检查目录是否存在
            if not os.path.exists(directory_path):
                return f"错误：目录不存在 - {directory_path}"

            if not os.path.isdir(directory_path):
                return f"错误：路径不是目录 - {directory_path}"

            # 检查目录是否为空
            is_empty = len(os.listdir(directory_path)) == 0

            if not is_empty and not recursive:
                file_count = sum([len(files) for _, _, files in os.walk(directory_path)])
                dir_count = sum([len(dirs) for _, dirs, _ in os.walk(directory_path)])
                return f"错误：目录非空，包含 {file_count} 个文件和 {dir_count} 个子目录\n设置 recursive=True 来强制删除"

            # 获取目录信息（用于确认）
            dir_info = f"目录: {directory_path}"
            if not is_empty:
                file_count = sum([len(files) for _, _, files in os.walk(directory_path)])
                dir_count = sum([len(dirs) for _, dirs, _ in os.walk(directory_path)])
                dir_info += f"\n包含: {file_count} 个文件, {dir_count} 个子目录"

            # 在实际应用中，这里应该有一个确认机制
            if confirm:
                import shutil
                if recursive or is_empty:
                    if recursive:
                        shutil.rmtree(directory_path)
                    else:
                        os.rmdir(directory_path)

                    # 验证删除结果
                    if not os.path.exists(directory_path):
                        action = "递归删除" if recursive else "删除"
                        return f"成功：目录已{action}\n{dir_info}"
                    else:
                        return "错误：目录删除失败"
                else:
                    return f"需要确认删除：\n{dir_info}"
            else:
                return f"需要确认删除：\n{dir_info}"

        except PermissionError:
            return f"错误：没有删除目录的权限 - {directory_path}"
        except Exception as e:
            return f"删除目录时出错：{str(e)}"

    # 创建目录工具
    @mcp.tool(name="create_directory")
    async def create_directory(
            directory_path: str,
            parents: bool = True,
            exist_ok: bool = True
    ) -> str:
        """创建目录

        Args:
            directory_path: 要创建的目录路径
            parents: 是否创建父目录，默认为True
            exist_ok: 目录已存在时是否不报错，默认为True

        Returns:
            创建操作结果信息
        """
        try:
            # 检查目录是否已存在
            if os.path.exists(directory_path):
                if os.path.isdir(directory_path):
                    if exist_ok:
                        return f"目录已存在: {directory_path}"
                    else:
                        return f"错误：目录已存在 - {directory_path}"
                else:
                    return f"错误：路径已存在但不是目录 - {directory_path}"

            # 创建目录
            if parents:
                os.makedirs(directory_path, exist_ok=exist_ok)
            else:
                os.mkdir(directory_path)

            # 验证创建结果
            if os.path.exists(directory_path) and os.path.isdir(directory_path):
                parent_action = "递归创建" if parents else "创建"
                return f"成功：目录已{parent_action} - {directory_path}"
            else:
                return "错误：目录创建失败"

        except PermissionError:
            return f"错误：没有创建目录的权限 - {directory_path}"
        except Exception as e:
            return f"创建目录时出错：{str(e)}"

    # 重命名工具
    @mcp.tool(name="rename_path")
    async def rename_path(
            old_path: str,
            new_path: str,
            overwrite: bool = False
    ) -> str:
        """重命名文件或目录

        Args:
            old_path: 原路径
            new_path: 新路径
            overwrite: 是否覆盖已存在的目标，默认为False

        Returns:
            重命名操作结果信息
        """
        try:
            # 检查原路径是否存在
            if not os.path.exists(old_path):
                return f"错误：原路径不存在 - {old_path}"

            # 检查新路径是否已存在
            if os.path.exists(new_path) and not overwrite:
                return f"错误：新路径已存在 - {new_path}，设置overwrite=True来覆盖"

            # 如果新路径存在且允许覆盖，先删除
            if os.path.exists(new_path) and overwrite:
                if os.path.isdir(new_path):
                    import shutil
                    shutil.rmtree(new_path)
                else:
                    os.remove(new_path)

            # 执行重命名
            os.rename(old_path, new_path)

            # 验证重命名结果
            if not os.path.exists(old_path) and os.path.exists(new_path):
                item_type = "目录" if os.path.isdir(new_path) else "文件"
                return f"成功：{item_type}已重命名\n原名称: {old_path}\n新名称: {new_path}"
            else:
                return "错误：重命名操作可能未完成"

        except PermissionError:
            return f"错误：没有重命名权限 - {old_path} 或 {new_path}"
        except Exception as e:
            return f"重命名时出错：{str(e)}"

    # 获取路径信息工具
    @mcp.tool(name="get_path_info")
    async def get_path_info(path: str) -> str:
        """获取文件或目录的详细信息

        Args:
            path: 要检查的路径

        Returns:
            路径的详细信息
        """
        try:
            if not os.path.exists(path):
                return f"错误：路径不存在 - {path}"

            import stat
            import time
            from datetime import datetime

            stat_info = os.stat(path)

            info = [
                f"路径: {path}",
                f"类型: {'目录' if os.path.isdir(path) else '文件'}",
                f"大小: {stat_info.st_size} 字节",
                f"权限: {oct(stat_info.st_mode)[-3:]}",
                f"所有者: {stat_info.st_uid}",
                f"组: {stat_info.st_gid}",
                f"创建时间: {datetime.fromtimestamp(stat_info.st_ctime).strftime('%Y-%m-%d %H:%M:%S')}",
                f"修改时间: {datetime.fromtimestamp(stat_info.st_mtime).strftime('%Y-%m-%d %H:%M:%S')}",
                f"访问时间: {datetime.fromtimestamp(stat_info.st_atime).strftime('%Y-%m-%d %H:%M:%S')}",
            ]

            if os.path.isdir(path):
                # 目录额外信息
                items = os.listdir(path)
                file_count = len([item for item in items if os.path.isfile(os.path.join(path, item))])
                dir_count = len([item for item in items if os.path.isdir(os.path.join(path, item))])
                info.append(f"内容: {file_count} 个文件, {dir_count} 个子目录")
            else:
                # 文件额外信息
                import mimetypes
                mime_type, encoding = mimetypes.guess_type(path)
                if mime_type:
                    info.append(f"MIME类型: {mime_type}")
                if encoding:
                    info.append(f"编码: {encoding}")

            return "\n".join(info)

        except PermissionError:
            return f"错误：没有访问路径的权限 - {path}"
        except Exception as e:
            return f"获取路径信息时出错：{str(e)}"

    @mcp.tool(name="packmol_build_system")
    async def packmol_build_system(
            output_path: str = "system.pdb",
            box_size: Optional[List[float]] = None,
            tolerance: float = 2.0,
            filetype: str = "pdb",
            seed: Optional[int] = None,
            components: Optional[List[Dict[str, Any]]] = None,
            mixture_files: Optional[List[str]] = None
    ) -> str:
        """使用Packmol构建分子系统（混合溶液、界面系统等）

        Args:
            output_path: 输出文件路径，默认为system.pdb
            box_size: 盒子尺寸 [x, y, z] (Å)，默认为[50, 50, 50]
            tolerance: 分子间最小距离 (Å)，默认为2.0
            filetype: 输出文件类型，默认为pdb
            seed: 随机种子，用于可重复性
            components: 系统组分列表，每个组分为字典包含：
                - structure_file: 分子结构文件路径pdb
                - number: 分子数量
                - region: 区域定义，如"inside box 0 0 0 50 50 50"
            mixture_files: 混合文件列表，每行格式："file.xyz number [region]"

        Returns:
            建模结果信息
        """
        try:
            # 设置默认参数
            if box_size is None:
                box_size = [50.0, 50.0, 50.0]

            if components is None and mixture_files is None:
                return "错误：必须提供components或mixture_files参数"

            # 创建Packmol输入文件
            packmol_input = []

            # 添加标题
            packmol_input.append("# Packmol input file generated by MCP tool")
            packmol_input.append("")

            # 设置输出
            packmol_input.append(f"tolerance {tolerance}")
            packmol_input.append(f"filetype {filetype}")
            packmol_input.append(f"output {output_path}")
            packmol_input.append(f"pbc {box_size[0]} {box_size[1]} {box_size[2]}")

            # 设置随机种子
            if seed is not None:
                packmol_input.append(f"seed {seed}")
                packmol_input.append("")

            # 添加组分（通过components参数）
            if components:
                for i, comp in enumerate(components):
                    structure_file = comp.get('structure_file')
                    number = comp.get('number')
                    region = comp.get('region')

                    if not structure_file or number is None:
                        return f"错误：组分 {i} 缺少structure_file或number"

                    if not os.path.exists(structure_file):
                        return f"错误：分子结构文件不存在 - {structure_file}"

                    packmol_input.append(f"structure {structure_file}")
                    packmol_input.append(f"  number {number}")
                    if region:
                        packmol_input.append(f"  {region}")
                    else:
                        # 默认在整个盒子内
                        packmol_input.append(f"  inside box 0 0 0 {box_size[0]} {box_size[1]} {box_size[2]}")
                    packmol_input.append("end structure")
                    packmol_input.append("")

            # 添加混合文件
            if mixture_files:
                for mix_file in mixture_files:
                    if not os.path.exists(mix_file):
                        return f"错误：混合文件不存在 - {mix_file}"
                    packmol_input.append(f"source {mix_file}")
                    packmol_input.append("")

            # 写入Packmol输入文件
            input_filename = "packmol_input.inp"
            with open(input_filename, 'w') as f:
                f.write('\n'.join(packmol_input))

            # 执行Packmol
            cmd = ["packmol", "<", input_filename]

            try:
                # 使用shell=True来支持输入重定向
                result = subprocess.run(
                    ' '.join(cmd),
                    shell=True,
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=300  # 5分钟超时
                )

                # 检查输出文件
                if os.path.exists(output_path):
                    # 获取系统信息
                    atom_count = count_atoms_in_pdb(output_path)
                    packmol_info = extract_packmol_info(result.stdout)

                    success_msg = f"成功：分子系统已构建\n输出文件: {output_path}\n原子数量: {atom_count}\n盒子尺寸: {box_size} Å"
                    if packmol_info:
                        success_msg += f"\nPackmol信息:\n{packmol_info}"

                    # 清理输入文件
                    if os.path.exists(input_filename):
                        os.remove(input_filename)

                    return success_msg
                else:
                    return f"错误：Packmol执行成功但未生成输出文件\n输出: {result.stdout}\n错误: {result.stderr}"

            except subprocess.TimeoutExpired:
                return "错误：Packmol执行超时（5分钟），可能系统过于复杂"

            except subprocess.CalledProcessError as e:
                error_msg = f"Packmol执行失败：\n返回码：{e.returncode}"
                if e.stdout:
                    error_msg += f"\n输出：{e.stdout}"
                if e.stderr:
                    error_msg += f"\n错误：{e.stderr}"
                return error_msg

        except Exception as e:
            return f"构建分子系统时出错：{str(e)}"

    # 辅助函数：提取Packmol输出信息
    def extract_packmol_info(output: str) -> str:
        """从Packmol输出中提取关键信息"""
        lines = output.split('\n')
        info_lines = []
        for line in lines:
            if 'Success!' in line or 'Molecules placed:' in line or 'Time:' in line:
                info_lines.append(line.strip())
        return '\n'.join(info_lines)
    # 辅助函数：统计PDB文件中的原子数量
    def count_atoms_in_pdb(pdb_path: str) -> int:
        """统计PDB文件中的原子数量"""
        try:
            count = 0
            with open(pdb_path, 'r') as f:
                for line in f:
                    if line.startswith('ATOM') or line.startswith('HETATM'):
                        count += 1
            return count
        except:
            return 0


    # 检查Packmol可用性工具
    @mcp.tool(name="check_packmol_availability")
    async def check_packmol_availability() -> str:
        """检查Packmol是否可用

        Returns:
            Packmol版本信息或错误消息
        """
        try:
            result = subprocess.run(
                ["packmol", "--version"],
                capture_output=True,
                text=True,
                check=True
            )
            return f"Packmol可用：\n{result.stdout}"
        except (subprocess.CalledProcessError, FileNotFoundError):
            return "错误：Packmol不可用，请确保已正确安装并添加到PATH环境变量中"

    @mcp.tool(name="gro_pdb_convert")
    def convert(
            mode: str,
            input_path: str,
            output_path: str = None
    ) -> str:
        """
        Convert between GRO and PDB using GROMACS.

        Args:
            mode: "gro2pdb" or "pdb2gro"
            input_path: Path to input file (.gro or .pdb)
            output_path: Optional path for output file

        Returns:
            str: Path to generated file
        """
        return convert_structure(mode, input_path, output_path)
    def convert_structure(mode: str, input_path: str, output_path: str = None) -> str:
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")

        # 判断转换方向
        if mode not in ["gro2pdb", "pdb2gro"]:
            raise ValueError("Mode must be 'gro2pdb' or 'pdb2gro'")

        # 自动生成输出路径
        if output_path is None:
            base, _ = os.path.splitext(input_path)
            output_path = base + (".pdb" if mode == "gro2pdb" else ".gro")

        # 执行 GROMACS editconf 命令
        cmd = ["gmx", "editconf", "-f", input_path, "-o", output_path]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"GROMACS editconf failed:\n{e.stderr.decode()}")

        if not os.path.exists(output_path):
            raise RuntimeError("Output file not generated.")

        return f"✅ Conversion successful! Output file: {output_path}"
# GROMACS_AGENT_MCP
    # 预定义的合法 MDP 类型
    @mcp.tool(name="mcp_write")
    async def mcp_write(
            mcp_tags: Optional[Dict] = None,
            job_type: Literal["energy_min", "nvt", "npt", "md"] = "energy_min",
            directory: str = ".",
    ) -> Dict:
        """
        智能生成 GROMACS MDP 内容：
        - 让 LLM 判断应该使用哪个类型的 MDP 模板；
        - 限制只能从预定义类型中选择；
        - 支持在模板基础上局部修改。
        """
        if mcp_tags is None:
            mcp_tags = {}

        # 复制默认模板
        mcp_data = settings["GROMACS_default_mdp"][job_type]

        # 应用用户自定义修改
        for key, val in (mcp_tags or {}).items():
            mcp_data[key] = val

        # 生成内容字符串（或写入文件）
        mdp_text = "\n".join(f"{k:<20}= {v}" for k, v in mcp_data.items())
        output_path = f"{directory}/{job_type}.mdp"

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(mdp_text)

        return {
            "mdp_type": job_type,
            "output_file": output_path,
            "used_parameters": mcp_data,
        }

    @mcp.tool(name="gmx_grompp")
    async def gmx_grompp(
            mdp_path: str,
            gro_path: str,
            topol_path: str,
            ndx_path: Optional[str] = None,
            maxwarn: Optional[str] = None,
            output_tpr: str = "topol.tpr"
    ) -> str:
        """调用gmx grompp生成MD可执行tpr文件

        Args:
            mdp_path：mdp文件的路径
            gro_path：gro文件的路径
            topol_path：topol文件的路径
            ndx_path: ndx文件的路径（可选）
            maxwarn: 允许的最大警告数（可选）
            output_tpr: 输出的tpr文件名，默认为topol.tpr

        Returns:
            执行结果的详细信息
        """

        # 检查必需文件是否存在
        required_files = [mdp_path, gro_path, topol_path]
        for file_path in required_files:
            if not os.path.exists(file_path):
                return f"错误：文件不存在 - {file_path}"

        # 构建gmx grompp命令
        cmd = ["gmx", "grompp", "-f", mdp_path, "-c", gro_path, "-p", topol_path, "-o", output_tpr]

        # 添加可选参数
        if ndx_path and os.path.exists(ndx_path):
            cmd.extend(["-n", ndx_path])

        if maxwarn is not None:
            cmd.extend(["-maxwarn", maxwarn])

        try:
            # 执行命令
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                cwd=os.path.dirname(mdp_path) or "."
            )

            # 检查输出文件是否生成
            if os.path.exists(output_tpr):
                return f"成功：tpr文件 '{output_tpr}' 已生成\n输出信息：{result.stdout}"
            else:
                return f"警告：命令执行成功但未生成tpr文件\n输出信息：{result.stdout}\n错误信息：{result.stderr}"

        except subprocess.CalledProcessError as e:
            error_msg = f"gmx grompp执行失败：\n返回码：{e.returncode}\n错误输出：{e.stderr}"
            if e.stdout:
                error_msg += f"\n标准输出：{e.stdout}"
            return error_msg

        except FileNotFoundError:
            return "错误：未找到gmx命令，请确保GROMACS已正确安装并添加到PATH环境变量中"

        except Exception as e:
            return f"未知错误：{str(e)}"

    # gmx mdrun工具
    @mcp.tool(name="gmx_mdrun")
    async def gmx_mdrun(
            tpr_path: str,
            deffnm: str = "md",
            nt: Optional[int] = None,
            ntmpi: Optional[int] = None,
            ntomp: Optional[int] = None,
            gpu_id: Optional[str] = None,
            pin: str = "auto",
            nobackup: bool = True,
            cpt: Optional[float] = None,
            append: bool = True,
            v: bool = False,
            steps: Optional[int] = None
    ) -> str:
        """调用gmx mdrun运行分子动力学模拟

        Args:
            tpr_path: tpr输入文件的路径
            deffnm: 输出文件的前缀，默认为"md"
            nt: 使用的总线程数
            ntmpi: 使用的MPI进程数
            ntmpi: 使用的OpenMP线程数（每个MPI进程）
            gpu_id: 使用的GPU ID（如"0"或"0,1"）
            pin: 线程绑定设置，默认为"auto"
            nobackup: 是否不备份已有文件，默认为True
            cpt: 检查点间隔时间（分钟）
            append: 是否追加到现有输出文件，默认为True
            v: 是否输出详细日志，默认为False
            steps: 覆盖模拟步数（从tpr文件中）

        Returns:
            模拟执行结果的详细信息
        """

        # 检查tpr文件是否存在
        if not os.path.exists(tpr_path):
            return f"错误：tpr文件不存在 - {tpr_path}"

        # 构建gmx mdrun命令
        cmd = ["gmx", "mdrun"]

        # 添加必需参数
        cmd.extend(["-s", tpr_path])
        cmd.extend(["-deffnm", deffnm])

        # 添加可选参数
        if nt is not None:
            cmd.extend(["-nt", str(nt)])

        if ntmpi is not None:
            cmd.extend(["-ntmpi", str(ntmpi)])

        if ntmpi is not None:
            cmd.extend(["-ntomp", str(ntomp)])

        if gpu_id is not None:
            cmd.extend(["-gpu_id", gpu_id])

        if pin != "auto":
            cmd.extend(["-pin", pin])

        if nobackup:
            cmd.append("-nobackup")

        if cpt is not None:
            cmd.extend(["-cpt", str(cpt)])

        if not append:
            cmd.append("-noappend")

        if v:
            cmd.append("-v")

        if steps is not None:
            cmd.extend(["-nsteps", str(steps)])

        try:
            # 获取工作目录
            work_dir = os.path.dirname(tpr_path) or "."

            # 执行命令
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                cwd=work_dir,
                timeout=3600  # 1小时超时
            )

            # 检查关键输出文件是否生成
            output_files = [
                f"{deffnm}.gro",  # 最终结构
                f"{deffnm}.trr",  # 轨迹文件
                f"{deffnm}.edr",  # 能量文件
                f"{deffnm}.log",  # 日志文件
            ]

            existing_files = []
            for file in output_files:
                if os.path.exists(os.path.join(work_dir, file)):
                    existing_files.append(file)

            success_msg = f"成功：分子动力学模拟完成\n输出文件前缀: {deffnm}\n生成的输出文件: {', '.join(existing_files)}"

            if result.stdout:
                success_msg += f"\n标准输出:\n{result.stdout}"

            return success_msg

        except subprocess.TimeoutExpired:
            return f"警告：模拟超时，但可能仍在运行。输出文件前缀: {deffnm}"

        except subprocess.CalledProcessError as e:
            error_msg = f"gmx mdrun执行失败：\n返回码：{e.returncode}\n命令：{' '.join(cmd)}"
            if e.stderr:
                error_msg += f"\n错误输出：{e.stderr}"
            if e.stdout:
                error_msg += f"\n标准输出：{e.stdout}"
            return error_msg

        except FileNotFoundError:
            return "错误：未找到gmx命令，请确保GROMACS已正确安装并添加到PATH环境变量中"

        except Exception as e:
            return f"未知错误：{str(e)}"

    # 检查模拟状态工具
    @mcp.tool(name="check_mdrun_status")
    async def check_mdrun_status(deffnm: str = "md", directory: str = ".") -> str:
        """检查分子动力学模拟的运行状态和输出文件

        Args:
            deffnm: 输出文件前缀，默认为"md"
            directory: 检查的目录，默认为当前目录

        Returns:
            模拟状态和文件信息
        """
        try:
            work_dir = directory
            files_to_check = [
                f"{deffnm}.gro",  # 最终结构
                f"{deffnm}.trr",  # 轨迹文件
                f"{deffnm}.edr",  # 能量文件
                f"{deffnm}.log",  # 日志文件
                f"{deffnm}.cpt",  # 检查点文件
                f"{deffnm}.xtc",  # 压缩轨迹文件（如果存在）
            ]

            status = []
            file_info = []

            for filename in files_to_check:
                filepath = os.path.join(work_dir, filename)
                if os.path.exists(filepath):
                    size = os.path.getsize(filepath)
                    file_info.append(f"✓ {filename} ({size} 字节)")
                else:
                    file_info.append(f"✗ {filename} (不存在)")

            # 检查日志文件内容
            log_file = os.path.join(work_dir, f"{deffnm}.log")
            if os.path.exists(log_file):
                try:
                    with open(log_file, 'r') as f:
                        lines = f.readlines()
                        if lines:
                            # 检查最后几行是否有完成信息
                            last_lines = lines[-10:]  # 最后10行
                            for line in reversed(last_lines):
                                if "Finished mdrun" in line:
                                    status.append("状态: 模拟已完成")
                                    break
                                elif "Writing final coordinates" in line:
                                    status.append("状态: 正在写入最终坐标")
                                    break
                            else:
                                status.append("状态: 模拟可能仍在运行或异常终止")
                except Exception as e:
                    status.append(f"状态: 无法读取日志文件 - {str(e)}")
            else:
                status.append("状态: 未找到日志文件，模拟可能未开始")

            result = [f"模拟状态检查 - 文件前缀: {deffnm}", ""]
            result.extend(status)
            result.append("\n文件状态:")
            result.extend(file_info)

            return "\n".join(result)

        except Exception as e:
            return f"检查模拟状态时出错：{str(e)}"

    # 添加一个辅助工具来检查GROMACS是否可用
    @mcp.tool(name="check_gmx_availability")
    async def check_gmx_availability() -> str:
        """检查GROMACS是否可用

        Returns:
            GROMACS版本信息或错误消息
        """
        try:
            result = subprocess.run(
                ["gmx", "--version"],
                capture_output=True,
                text=True,
                check=True
            )
            return f"GROMACS可用：\n{result.stdout}"
        except (subprocess.CalledProcessError, FileNotFoundError):
            return "错误：GROMACS不可用，请确保已正确安装"

    # 添加一个工具来验证输入文件
    @mcp.tool(name="validate_input_files")
    async def validate_input_files(
            mdp_path: Optional[str] = None,
            gro_path: Optional[str] = None,
            topol_path: Optional[str] = None,
            ndx_path: Optional[str] = None
    ) -> str:
        """验证GROMACS输入文件是否存在

        Args:
            mdp_path: mdp文件的路径
            gro_path: gro文件的路径
            topol_path: topol文件的路径
            ndx_path: ndx文件的路径

        Returns:
            文件验证结果
        """
        files_to_check = []
        if mdp_path:
            files_to_check.append(("mdp", mdp_path))
        if gro_path:
            files_to_check.append(("gro", gro_path))
        if topol_path:
            files_to_check.append(("topol", topol_path))
        if ndx_path:
            files_to_check.append(("ndx", ndx_path))

        results = []
        for file_type, file_path in files_to_check:
            if os.path.exists(file_path):
                results.append(f"✓ {file_type}文件存在: {file_path}")
            else:
                results.append(f"✗ {file_type}文件不存在: {file_path}")

        return "\n".join(results) if results else "未指定要检查的文件"   
    @mcp.tool(name="download_gromacs_itp")
    def download_gromacs_itp(smiles_code: str, output_dir: str = "ligpargen_files") -> str:
        """
        从LigPargen网站上下载GROMACS itp,gro,pdb文件，OPLS力场

        Args:
            smiles_code: 分子的SMILES字符串
            output_dir: 输出目录，默认为"ligpargen_files"

        Returns:
            下载结果的字符串信息
        """
        # 创建PoolManager，禁用SSL验证
        # 创建PoolManager，禁用SSL验证
        http = urllib3.PoolManager(
            cert_reqs='CERT_NONE',
            assert_hostname=False,
            retries=urllib3.Retry(3)
        )

        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Origin': 'https://traken.chem.yale.edu',
            'Referer': 'https://traken.chem.yale.edu/ligpargen/',
            'Content-Type': 'multipart/form-data'
        }

        # 准备表单数据
        fields = {
            'smiData': smiles_code,
            'molpdbfile': ('', '', 'application/octet-stream'),
            'checkopt': '0',
            'chargetype': 'cm1a',
            'dropcharge': '0'
        }

        try:
            # 编码表单数据
            encoded_data, content_type = urllib3.encode_multipart_formdata(fields)
            headers['Content-Type'] = content_type

            # 提交表单
            response = http.request(
                'POST',
                'https://traken.chem.yale.edu/cgi-bin/results_lpg.py',
                body=encoded_data,
                headers=headers
            )

            if response.status != 200:
                return f"请求失败: {response.status}"

            # 解析响应
            soup = BeautifulSoup(response.data.decode('utf-8'), 'html.parser')

            if not os.path.exists(output_dir):
                os.makedirs(output_dir)

            downloaded_files = []
            result_messages = []

            # 查找GROMACS部分的TOP按钮（ITP文件）
            gromacs_section = None
            for div in soup.find_all('div'):
                if 'GROMACS' in div.get_text():
                    gromacs_section = div
                    break

            # 下载GROMACS ITP文件
            if gromacs_section:
                for form in gromacs_section.find_all('form', {'action': 'download_lpg.py'}):
                    submit_btn = form.find('input', {'type': 'submit'})
                    file_input = form.find('input', {'name': 'fileout'})

                    if (submit_btn and submit_btn.get('value') == 'TOP' and
                            file_input and '.itp' in file_input.get('value', '')):

                        file_path = file_input.get('value')

                        # 下载GROMACS ITP文件
                        download_data = f"go=TOP&fileout={file_path}"

                        file_response = http.request(
                            'POST',
                            'https://traken.chem.yale.edu/cgi-bin/download_lpg.py',
                            body=download_data,
                            headers={'Content-Type': 'application/x-www-form-urlencoded'}
                        )

                        if file_response.status == 200:
                            filename = os.path.basename(file_path)
                            if not filename.endswith('.itp'):
                                filename = f"{filename.split('.')[0]}.itp"

                            filepath = os.path.join(output_dir, filename)

                            with open(filepath, 'wb') as f:
                                f.write(file_response.data)

                            downloaded_files.append(filepath)
                            result_messages.append(f"✓ 成功下载GROMACS ITP文件: {filename}")

            # 下载PDB文件
            for form in soup.find_all('form', {'action': 'download_lpg.py'}):
                submit_btn = form.find('input', {'type': 'submit'})
                file_input = form.find('input', {'name': 'fileout'})

                if (submit_btn and submit_btn.get('value') == 'PDB' and
                        file_input and '.pdb' in file_input.get('value', '')):

                    file_path = file_input.get('value')

                    # 下载PDB文件
                    download_data = f"go=PDB&fileout={file_path}"

                    file_response = http.request(
                        'POST',
                        'https://traken.chem.yale.edu/cgi-bin/download_lpg.py',
                        body=download_data,
                        headers={'Content-Type': 'application/x-www-form-urlencoded'}
                    )
    
                    if file_response.status == 200:
                        filename = os.path.basename(file_path)
                        if not filename.endswith('.pdb'):
                            filename = f"{filename.split('.')[0]}.pdb"
    
                        filepath = os.path.join(output_dir, filename)
    
                        with open(filepath, 'wb') as f:
                            f.write(file_response.data)
    
                        downloaded_files.append(filepath)
                        result_messages.append(f"✓ 成功下载PDB文件: {filename}")
    
            if result_messages:
                return "\n".join(result_messages)
            else:
                return "未找到可下载的ITP或PDB文件"
    
        except Exception as e:
            return f"处理过程中出错: {str(e)}"
    mcp.run(transport="streamable-http")
if __name__ == '__main__':
    main()
