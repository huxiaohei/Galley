"""命令行的 typer 对象：总入口和 config / comfy / batch 三组子命令。各个命令文件往这里登记。"""
import typer

app = typer.Typer(help="Galley 命令行：配置检查、ComfyUI 节点安装、单次工作流运行、修图定稿、音效、动画、批量生成。",
                  no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)
config_app = typer.Typer(help="配置相关命令", no_args_is_help=True)
comfy_app = typer.Typer(help="ComfyUI 相关命令", no_args_is_help=True)
batch_app = typer.Typer(help="批量生成：清单 → 候选 → 质检 → 挑选 → 定稿", no_args_is_help=True)
app.add_typer(config_app, name="config")
app.add_typer(comfy_app, name="comfy")
app.add_typer(batch_app, name="batch")
