#!/usr/bin/env python3
"""
Script para executar testes do Meeting Processor V2.

Este script facilita a execução de testes com diferentes configurações:
- Testes unitários
- Testes de integração
- Testes completos
- Com cobertura de código
- Com relatórios detalhados
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path


def run_command(command, description):
    """Executa um comando e retorna o resultado."""
    print(f"\n{'='*60}")
    print(f"🚀 {description}")
    print(f"{'='*60}")
    print(f"Comando: {command}")
    print()
    
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    
    if result.returncode == 0:
        print(f"✅ {description} - SUCESSO")
        if result.stdout:
            print(result.stdout)
    else:
        print(f"❌ {description} - FALHOU")
        if result.stderr:
            print(result.stderr)
        if result.stdout:
            print(result.stdout)
    
    return result.returncode == 0


def install_test_dependencies():
    """Instala dependências de teste."""
    print("📦 Instalando dependências de teste...")
    return run_command(
        "pip install -r requirements-test.txt",
        "Instalação de dependências de teste"
    )


def run_unit_tests():
    """Executa testes unitários."""
    return run_command(
        "pytest tests/unit/ -v --tb=short",
        "Testes Unitários"
    )


def run_integration_tests():
    """Executa testes de integração."""
    return run_command(
        "pytest tests/integration/ -v --tb=short",
        "Testes de Integração"
    )


def run_all_tests():
    """Executa todos os testes."""
    return run_command(
        "pytest tests/ -v --tb=short",
        "Todos os Testes"
    )


def run_tests_with_coverage():
    """Executa testes com cobertura de código."""
    return run_command(
        "pytest tests/ --cov=app --cov-report=html --cov-report=term-missing -v",
        "Testes com Cobertura de Código"
    )


def run_specific_test(test_path):
    """Executa um teste específico."""
    return run_command(
        f"pytest {test_path} -v --tb=short",
        f"Teste Específico: {test_path}"
    )


def run_tests_by_marker(marker):
    """Executa testes por marcador."""
    return run_command(
        f"pytest -m {marker} -v --tb=short",
        f"Testes com Marcador: {marker}"
    )


def lint_code():
    """Executa linting do código."""
    return run_command(
        "flake8 app/ tests/ --max-line-length=100 --ignore=E203,W503",
        "Linting do Código"
    )


def format_code():
    """Formata o código com black."""
    return run_command(
        "black app/ tests/ --line-length=100",
        "Formatação do Código"
    )


def check_types():
    """Verifica tipos com mypy."""
    return run_command(
        "mypy app/ --ignore-missing-imports",
        "Verificação de Tipos"
    )


def main():
    """Função principal do script."""
    parser = argparse.ArgumentParser(
        description="Script para executar testes do Meeting Processor V2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:
  python run_tests.py --unit                    # Testes unitários
  python run_tests.py --integration             # Testes de integração
  python run_tests.py --all                     # Todos os testes
  python run_tests.py --coverage                # Testes com cobertura
  python run_tests.py --test tests/unit/test_schemas.py  # Teste específico
  python run_tests.py --marker schemas          # Testes com marcador
  python run_tests.py --lint                    # Linting
  python run_tests.py --format                  # Formatação
  python run_tests.py --types                   # Verificação de tipos
  python run_tests.py --full                    # Execução completa
        """
    )
    
    parser.add_argument("--unit", action="store_true", help="Executar testes unitários")
    parser.add_argument("--integration", action="store_true", help="Executar testes de integração")
    parser.add_argument("--all", action="store_true", help="Executar todos os testes")
    parser.add_argument("--coverage", action="store_true", help="Executar testes com cobertura")
    parser.add_argument("--test", type=str, help="Executar teste específico")
    parser.add_argument("--marker", type=str, help="Executar testes com marcador específico")
    parser.add_argument("--lint", action="store_true", help="Executar linting")
    parser.add_argument("--format", action="store_true", help="Formatar código")
    parser.add_argument("--types", action="store_true", help="Verificar tipos")
    parser.add_argument("--install", action="store_true", help="Instalar dependências de teste")
    parser.add_argument("--full", action="store_true", help="Execução completa (install + lint + format + types + coverage)")
    
    args = parser.parse_args()
    
    # Verificar se estamos no diretório correto
    if not Path("app").exists():
        print("❌ Erro: Execute este script no diretório raiz do projeto")
        sys.exit(1)
    
    success = True
    
    # Execução completa
    if args.full:
        print("🎯 Executando pipeline completo de qualidade...")
        
        if not install_test_dependencies():
            success = False
        
        if not format_code():
            success = False
        
        if not lint_code():
            success = False
        
        if not check_types():
            success = False
        
        if not run_tests_with_coverage():
            success = False
        
        print(f"\n{'='*60}")
        if success:
            print("🎉 PIPELINE COMPLETO - SUCESSO!")
        else:
            print("💥 PIPELINE COMPLETO - FALHOU!")
        print(f"{'='*60}")
        
        sys.exit(0 if success else 1)
    
    # Execuções individuais
    if args.install:
        success = install_test_dependencies()
    
    if args.format:
        success = format_code() and success
    
    if args.lint:
        success = lint_code() and success
    
    if args.types:
        success = check_types() and success
    
    if args.unit:
        success = run_unit_tests() and success
    
    if args.integration:
        success = run_integration_tests() and success
    
    if args.all:
        success = run_all_tests() and success
    
    if args.coverage:
        success = run_tests_with_coverage() and success
    
    if args.test:
        success = run_specific_test(args.test) and success
    
    if args.marker:
        success = run_tests_by_marker(args.marker) and success
    
    # Se nenhum argumento foi fornecido, executar todos os testes
    if not any(vars(args).values()):
        print("🎯 Nenhum argumento fornecido. Executando todos os testes...")
        success = run_all_tests()
    
    # Resultado final
    print(f"\n{'='*60}")
    if success:
        print("🎉 EXECUÇÃO CONCLUÍDA COM SUCESSO!")
    else:
        print("💥 EXECUÇÃO FALHOU!")
    print(f"{'='*60}")
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()

